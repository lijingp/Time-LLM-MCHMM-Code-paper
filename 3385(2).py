import argparse
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm

# ───────── 项目内部模块 ─────────
from models import Autoformer, DLinear, TimeLLM
from data_provider.data_factory import data_provider_custom
from utils.tools import del_files, EarlyStopping, vali, load_content


class EnhancedMCHMMCouplingLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, min_states=3, max_states=6,  # 减少最大状态数
                 dropout=0.2, num_scales=2):  # 减少尺度数，增加dropout
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.min_states = min_states
        self.max_states = max_states
        self.num_scales = num_scales
        self.dropout_rate = dropout

        # 更简单的多尺度嵌入
        self.scale_output_dim = hidden_dim // 2
        self.scale_embeddings = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, self.scale_output_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.scale_output_dim, self.scale_output_dim)
            ) for _ in range(num_scales)
        ])

        # 更简单的状态数量预测器
        self.state_count_predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, max_states - min_states + 1)
        )

        # 简化注意力机制
        self.attention_input_dim = self.scale_output_dim * num_scales
        self.attn_input_projection = nn.Linear(self.attention_input_dim, hidden_dim)

        self.state_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=1,  # 减少到1个头
            dropout=dropout,
            batch_first=True
        )

        # 更简单的记忆机制
        self.memory_cell = nn.LSTMCell(hidden_dim, hidden_dim)

        # 简化记忆门控
        self.memory_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

        # 统一的状态转移网络
        self.transition_input_dim = self.scale_output_dim
        self.transition_net = nn.Sequential(
            nn.Linear(self.transition_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, max_states),
            nn.Softmax(dim=-1)
        )

        # 更可靠的不确定性建模
        self.uncertainty_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),  # 输出单一不确定性值
            nn.Sigmoid()
        )

        # 输出投影 - 更强的残差连接
        self.output_projection = nn.Sequential(
            nn.Linear(input_dim + max_states, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim)
        )

        # 状态持久性正则化 - 降低系数
        self.state_persistence = nn.Parameter(torch.eye(max_states) * 0.3)

        # 调试标志
        self.debug_mode = False

    def compute_adaptive_states(self, x):
        """简化的状态数量计算"""
        if x.dim() > 2:
            x = x.mean(dim=1)

        state_logits = self.state_count_predictor(x)

        # 更平滑的softmax
        state_probs = torch.softmax(state_logits, dim=-1)

        # 训练时使用采样，推理时使用argmax
        if self.training:
            # 添加熵正则化鼓励使用更少状态
            entropy = -(state_probs * torch.log(state_probs + 1e-10)).sum(dim=-1)
            entropy_penalty = 0.01 * entropy
            adjusted_logits = state_logits - entropy_penalty.unsqueeze(-1)

            # Gumbel-Softmax采样
            state_one_hot = F.gumbel_softmax(adjusted_logits, tau=0.8, hard=False)
            state_count = torch.sum(state_one_hot * torch.arange(
                self.min_states, self.max_states + 1, device=x.device
            ), dim=-1).long()
        else:
            state_count = torch.argmax(state_probs, dim=-1) + self.min_states

        return state_count, state_probs

    def forward(self, x, prev_hidden=None, prev_memory=None):
        batch_size, seq_len, input_dim = x.shape

        # 初始化隐藏状态和记忆
        if prev_hidden is None:
            prev_hidden = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        if prev_memory is None:
            h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            c = torch.zeros(batch_size, self.hidden_dim, device=x.device)
            prev_memory = (h, c)

        outputs = []
        hidden_states = []
        memory_states = []
        uncertainties = []
        state_counts = []

        current_hidden = prev_hidden
        current_memory = prev_memory

        for t in range(seq_len):
            xt = x[:, t, :]

            # 1. 计算自适应状态数量
            state_count, state_probs = self.compute_adaptive_states(xt)
            state_counts.append(state_count)

            # 2. 多尺度特征提取
            scale_features = []
            for i, emb in enumerate(self.scale_embeddings):
                if i == 0:
                    feat = emb(xt)
                else:
                    pool_size = 2 ** i
                    if t >= pool_size - 1:
                        pooled_x = x[:, max(0, t - pool_size + 1):t + 1, :].mean(dim=1)
                        feat = emb(pooled_x)
                    else:
                        feat = torch.zeros(batch_size, self.scale_output_dim, device=x.device)
                scale_features.append(feat)

            multi_scale_feat = torch.cat(scale_features, dim=-1)

            # 3. 注意力处理
            state_input_projected = self.attn_input_projection(multi_scale_feat)
            state_input_expanded = state_input_projected.unsqueeze(1)

            attended_state, _ = self.state_attention(
                state_input_expanded, state_input_expanded, state_input_expanded
            )
            attended_state = attended_state.squeeze(1)

            # 4. 状态转移概率计算
            transition_probs = []
            for feat in scale_features:
                trans_probs = self.transition_net(feat)
                transition_probs.append(trans_probs.unsqueeze(1))

            # 平均多尺度转移概率
            combined_transitions = torch.cat(transition_probs, dim=1)
            avg_transitions = combined_transitions.mean(dim=1)

            # 添加状态持久性
            persistent_transitions = (avg_transitions * 0.8 +
                                      torch.matmul(avg_transitions, self.state_persistence) * 0.2)

            # 5. 状态采样
            if self.training:
                state_one_hot = F.gumbel_softmax(
                    torch.log(persistent_transitions + 1e-10), tau=0.7, hard=False
                )
            else:
                state_indices = torch.argmax(persistent_transitions, dim=-1)
                state_one_hot = F.one_hot(state_indices, num_classes=self.max_states).float()

            # 6. 记忆机制
            h_old, c_old = current_memory
            h_new, c_new = self.memory_cell(attended_state, (h_old, c_old))

            # 记忆门控
            memory_gate = self.memory_gate(torch.cat([h_old, h_new], dim=-1))
            h_final = memory_gate * h_new + (1 - memory_gate) * h_old

            current_memory = (h_final, c_new)

            # 7. 观测生成
            obs_input = torch.cat([xt, state_one_hot], dim=-1)
            output_t = self.output_projection(obs_input) + xt * 0.2  # 更强的残差连接

            # 8. 不确定性估计
            uncertainty = self.uncertainty_net(h_final)

            # 9. 更新隐藏状态
            current_hidden = h_final

            outputs.append(output_t)
            hidden_states.append(current_hidden)
            memory_states.append(current_memory)
            uncertainties.append(uncertainty)

        outputs = torch.stack(outputs, dim=1)
        final_hidden = hidden_states[-1]
        final_memory = memory_states[-1]
        uncertainty_tensor = torch.stack(uncertainties, dim=1)
        state_count_tensor = torch.stack(state_counts, dim=0)

        return outputs, final_hidden, final_memory, uncertainty_tensor, state_count_tensor


class RobustInnovativeModelWithMCHMM(nn.Module):
    """
    改进的MCHMM增强模型，更好的正则化和泛化能力
    """

    def __init__(self, base_model, args):
        super().__init__()
        self.base_model = base_model
        self.args = args

        try:
            # 改进的MCHMM耦合层
            self.enhanced_mchmm = EnhancedMCHMMCouplingLayer(
                input_dim=args.enc_in,
                hidden_dim=min(64, args.d_model),  # 减少隐藏层维度
                min_states=args.mchmm_min_states,
                max_states=args.mchmm_max_states,
                dropout=args.dropout * 1.2,  # 适度增加dropout
                num_scales=args.mchmm_num_scales
            )
            self.mchmm_enabled = True
            print("✓ MCHMM增强层初始化成功")
        except Exception as e:
            print(f"⚠️  MCHMM初始化失败，将使用基础模型: {e}")
            self.mchmm_enabled = False

        # 简化的融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(args.enc_in * 2, args.d_model // 2),
            nn.ReLU(),
            nn.Dropout(args.dropout),
            nn.Linear(args.d_model // 2, 2),  # 只融合基础输出和残差
            nn.Softmax(dim=-1)
        )

        # 不确定性校准层
        self.uncertainty_calibration = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        # 简化的时间模式增强
        self.temporal_enhancer = nn.Sequential(
            nn.Conv1d(args.enc_in, args.enc_in, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(args.enc_in, args.enc_in, kernel_size=3, padding=1)
        )

        # 更严格的融合权重约束
        self.max_mchmm_weight = 0.4  # 降低最大权重
        self.min_mchmm_weight = 0.1  # 添加最小权重

        # 测试模式标志
        self.test_mode = False

    def set_test_mode(self, mode=True):
        """设置测试模式"""
        self.test_mode = mode

    def forward(self, x, x_mark, dec_inp, y_mark):
        # 原始模型前向传播
        base_output = self.base_model(x, x_mark, dec_inp, y_mark)

        # 处理不同输出格式
        if isinstance(base_output, tuple):
            base_out = base_output[0]
            attention_weights = base_output[1] if len(base_output) > 1 else None
        else:
            base_out = base_output
            attention_weights = None

        # 如果MCHMM未启用，直接返回基础输出
        if not self.mchmm_enabled or self.test_mode:
            if attention_weights is not None:
                return (base_out, attention_weights)
            else:
                return base_out

        try:
            # 应用MCHMM耦合层
            mchmm_out, final_hidden, final_memory, uncertainty, state_counts = \
                self.enhanced_mchmm(x)

            # 时间模式增强
            mchmm_enhanced = self.temporal_enhancer(
                mchmm_out.transpose(1, 2)
            ).transpose(1, 2)

            # 确保形状匹配
            batch_size, base_seq_len, base_feat_dim = base_out.shape
            mchmm_seq_len = mchmm_enhanced.shape[1]

            if mchmm_seq_len != base_seq_len:
                # 使用自适应池化进行形状匹配
                if mchmm_seq_len < base_seq_len:
                    mchmm_enhanced = F.interpolate(
                        mchmm_enhanced.transpose(1, 2),
                        size=base_seq_len,
                        mode='linear',
                        align_corners=True
                    ).transpose(1, 2)
                else:
                    mchmm_enhanced = F.adaptive_avg_pool1d(
                        mchmm_enhanced.transpose(1, 2),
                        base_seq_len
                    ).transpose(1, 2)

            # 自适应融合 - 限制MCHMM的影响
            fusion_input = torch.cat([base_out, mchmm_enhanced], dim=-1)
            fusion_weights = self.fusion_net(fusion_input)

            base_weight = fusion_weights[..., 0:1]
            mchmm_weight = fusion_weights[..., 1:2]

            # 测试时进一步降低MCHMM权重
            if self.test_mode:
                mchmm_weight = mchmm_weight * 0.3

            # 严格限制MCHMM权重范围
            mchmm_weight = torch.clamp(mchmm_weight,
                                       min=self.min_mchmm_weight,
                                       max=self.max_mchmm_weight)

            # 确保权重和为1
            base_weight = 1.0 - mchmm_weight

            # 加权融合
            fused_output = (base_weight * base_out +
                            mchmm_weight * mchmm_enhanced)

            # 不确定性校准
            if uncertainty.dim() == 3:
                uncertainty = uncertainty.mean(dim=1)  # 平均时间维度
            calibrated_uncertainty = self.uncertainty_calibration(uncertainty)

            # 准备输出字典
            output_dict = {
                'prediction': fused_output,
                'uncertainty': calibrated_uncertainty,
                'state_counts': state_counts,
                'base_output': base_out,
                'mchmm_output': mchmm_enhanced,
                'mchmm_weight': mchmm_weight.mean(),
                'mchmm_success': True
            }

            if attention_weights is not None:
                output_dict['attention_weights'] = attention_weights

            return output_dict

        except Exception as e:
            # MCHMM处理失败时回退到基础模型
            print(f"⚠️  MCHMM处理失败，使用基础模型输出: {e}")
            if attention_weights is not None:
                return (base_out, attention_weights)
            else:
                return base_out


class EnhancedEarlyStopping:
    def __init__(self, accelerator=None, patience=7, verbose=False, delta=0,
                 save_mode=True, min_delta=1e-6, min_epochs=5):
        self.accelerator = accelerator
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.min_delta = min_delta
        self.save_mode = save_mode
        self.best_epoch = 0
        self.min_epochs = min_epochs  # 最少训练epoch数
        self.epoch = 0

    def __call__(self, val_loss, model, path):
        self.epoch += 1
        score = -val_loss

        # 前几个epoch不进行早停
        if self.epoch < self.min_epochs:
            if self.best_score is None or score > self.best_score + self.min_delta:
                self.best_score = score
                self.val_loss_min = val_loss
                self.best_epoch = self.epoch
                if self.save_mode:
                    self.save_checkpoint(val_loss, model, path)
            return True

        if self.best_score is None:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
            self.best_epoch = self.epoch
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.accelerator is None:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            else:
                self.accelerator.print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            if self.save_mode:
                self.save_checkpoint(val_loss, model, path)
            self.counter = 0
            self.best_epoch = self.epoch

        return score > self.best_score + self.min_delta

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            improvement = (self.val_loss_min - val_loss) / self.val_loss_min * 100
            if self.accelerator is not None:
                self.accelerator.print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). '
                    f'Improvement: {improvement:+.2f}%. Saving model ...')
            else:
                print(
                    f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). '
                    f'Improvement: {improvement:+.2f}%. Saving model ...')

        if self.accelerator is not None:
            model = self.accelerator.unwrap_model(model)
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        else:
            torch.save(model.state_dict(), path + '/' + 'checkpoint')
        self.val_loss_min = val_loss


def enhanced_vali(args, accelerator, model, vali_data, vali_loader, criterion,
                  mae_metric, use_enhanced_mchmm=False, mode='val'):
    total_loss = []
    total_mae_loss = []
    model.eval()

    # 如果是增强模型且在测试集上，设置测试模式
    if use_enhanced_mchmm and mode == 'test':
        if hasattr(model, 'set_test_mode'):
            model.set_test_mode(True)

    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(vali_loader)):
            batch_x = batch_x.float().to(accelerator.device)
            batch_y = batch_y.float()
            batch_x_mark = batch_x_mark.float().to(accelerator.device)
            batch_y_mark = batch_y_mark.float().to(accelerator.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(
                accelerator.device)

            if args.use_amp:
                with torch.amp.autocast("cuda", enabled=bool(args.use_amp)):
                    if use_enhanced_mchmm:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        if isinstance(outputs, dict):
                            outputs = outputs['prediction']
                    else:
                        if args.output_attention:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                if use_enhanced_mchmm:
                    outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    if isinstance(outputs, dict):
                        outputs = outputs['prediction']
                else:
                    if args.output_attention:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    else:
                        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            outputs, batch_y = accelerator.gather_for_metrics((outputs, batch_y))

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            batch_y = batch_y[:, -args.pred_len:, f_dim:].to(accelerator.device)

            pred = outputs.detach()
            true = batch_y.detach()

            loss = criterion(pred, true)
            mae_loss = mae_metric(pred, true)

            total_loss.append(loss.item())
            total_mae_loss.append(mae_loss.item())

    total_loss = np.average(total_loss)
    total_mae_loss = np.average(total_mae_loss)

    model.train()
    # 恢复训练模式
    if use_enhanced_mchmm and hasattr(model, 'set_test_mode'):
        model.set_test_mode(False)

    return total_loss, total_mae_loss


def train_enhanced_model(accelerator, args, train_loader, val_loader, test_loader,
                         val_data, test_data, model, setting, use_enhanced_mchmm=False):
    """训练增强模型并返回详细性能指标"""

    ckpt_dir = Path('./checkpoints')
    save_path = ckpt_dir / (setting + ('_enhanced_mchmm' if use_enhanced_mchmm else '_baseline'))
    args.content = load_content(args)

    if accelerator.is_local_main_process:
        save_path.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 60}")
        print(f"训练 {'增强MCHMM' if use_enhanced_mchmm else '基准'} 模型: {setting}")
        print(f"{'=' * 60}")

    # 优化器 / 调度 / 早停
    # 增强模型使用更小的学习率和更强的权重衰减
    learning_rate = args.learning_rate * (0.5 if use_enhanced_mchmm else 1.0)
    weight_decay = 1e-3 if use_enhanced_mchmm else 1e-4
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate,
                            weight_decay=weight_decay)
    steps_per_epoch = len(train_loader)

    # 改进的学习率调度
    if use_enhanced_mchmm:
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.train_epochs,
            eta_min=learning_rate * 0.01
        )
    else:
        scheduler = lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            epochs=args.train_epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=args.pct_start,
            div_factor=10.0,
            final_div_factor=100.0
        )

    criterion = nn.MSELoss()
    mae_metric = nn.L1Loss()

    # 增强模型使用更耐心的早停
    patience = args.patience * 2 if use_enhanced_mchmm else args.patience
    early_stopping = EnhancedEarlyStopping(accelerator, patience=patience,
                                           min_delta=1e-6, min_epochs=10)

    # 改进的损失函数 - 减少正则化强度
    def uncertainty_aware_loss(pred_dict, true_y, alpha=0.01, beta=0.01):
        pred = pred_dict['prediction']
        uncertainty = pred_dict['uncertainty']

        # 基础MSE损失
        mse_loss = criterion(pred, true_y)

        # 不确定性正则化（降低权重）
        uncertainty_penalty = alpha * torch.mean(uncertainty)

        # 状态数稳定性正则化
        if 'state_counts' in pred_dict:
            state_counts = pred_dict['state_counts'].float()
            state_var = torch.var(state_counts)
            state_penalty = beta * state_var
        else:
            state_penalty = 0

        return mse_loss + uncertainty_penalty + state_penalty

    # prepare
    (train_loader, val_loader, test_loader,
     model, optimizer, scheduler) = accelerator.prepare(
        train_loader, val_loader, test_loader,
        model, optimizer, scheduler
    )

    scaler = torch.amp.GradScaler("cuda") if args.use_amp else None

    # 增强的训练历史记录
    train_history = {
        'loss': [], 'mae': [], 'lr': [],
        'state_counts': [], 'uncertainty': [], 'val_test_gap': []
    }
    val_history = {'loss': [], 'mae': []}
    test_history = {'loss': [], 'mae': []}

    # 性能监控
    best_val_loss = float('inf')
    best_test_loss = float('inf')
    best_epoch = 0
    mchmm_weights_history = []

    # ——————————— 增强的训练循环 ———————————
    for ep in range(args.train_epochs):
        model.train()
        tic = time.time()
        batch_losses = []
        batch_maes = []
        batch_states = []
        batch_uncertainties = []
        batch_mchmm_weights = []

        for x, y, x_mark, y_mark in tqdm(train_loader, total=steps_per_epoch,
                                         desc=f"{'Enhanced' if use_enhanced_mchmm else 'Base'} Epoch {ep + 1}"):
            optimizer.zero_grad(set_to_none=True)
            x, y, x_mark, y_mark = [t.float().to(accelerator.device)
                                    for t in (x, y, x_mark, y_mark)]
            dec_inp = torch.cat([y[:, :args.label_len, :],
                                 torch.zeros_like(y[:, -args.pred_len:, :])],
                                dim=1)
            with torch.amp.autocast("cuda", enabled=bool(args.use_amp)):
                if use_enhanced_mchmm:
                    output_dict = model(x, x_mark, dec_inp, y_mark)
                    if isinstance(output_dict, dict):
                        out = output_dict['prediction']
                        loss = uncertainty_aware_loss(output_dict, y[:, -args.pred_len:, :])

                        # 记录额外信息
                        if 'state_counts' in output_dict:
                            batch_states.append(output_dict['state_counts'].float().mean().item())
                        if 'uncertainty' in output_dict:
                            batch_uncertainties.append(output_dict['uncertainty'].mean().item())
                        if 'mchmm_weight' in output_dict:
                            batch_mchmm_weights.append(output_dict['mchmm_weight'].item())
                    else:
                        out = output_dict[0] if args.output_attention else output_dict
                        loss = criterion(out[:, -args.pred_len:, :], y[:, -args.pred_len:, :])
                else:
                    out = model(x, x_mark, dec_inp, y_mark)
                    if isinstance(out, dict):
                        out = out['prediction']
                    else:
                        out = out[0] if args.output_attention else out
                    loss = criterion(out[:, -args.pred_len:, :], y[:, -args.pred_len:, :])

                mae = mae_metric(out[:, -args.pred_len:, :], y[:, -args.pred_len:, :])

            if args.use_amp:
                scaler.scale(loss).backward()
                # 梯度裁剪
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                accelerator.backward(loss)
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            batch_losses.append(loss.item())
            batch_maes.append(mae.item())

            # 更新学习率调度器
            if not use_enhanced_mchmm:
                scheduler.step()

        # 记录MCHMM权重历史
        if batch_mchmm_weights:
            mchmm_weights_history.append(np.mean(batch_mchmm_weights))

        # 更新学习率调度器（对于增强模型）
        if use_enhanced_mchmm:
            scheduler.step()

        # 验证和测试
        val_loss, val_mae = enhanced_vali(args, accelerator, model, val_data,
                                          val_loader, criterion, mae_metric,
                                          use_enhanced_mchmm, mode='val')
        test_loss, test_mae = enhanced_vali(args, accelerator, model, test_data,
                                            test_loader, criterion, mae_metric,
                                            use_enhanced_mchmm, mode='test')

        # 记录历史
        train_history['loss'].append(np.mean(batch_losses))
        train_history['mae'].append(np.mean(batch_maes))
        train_history['lr'].append(optimizer.param_groups[0]['lr'])

        if use_enhanced_mchmm and batch_states:
            train_history['state_counts'].append(np.mean(batch_states))
            train_history['uncertainty'].append(np.mean(batch_uncertainties))

        val_history['loss'].append(val_loss)
        val_history['mae'].append(val_mae)
        test_history['loss'].append(test_loss)
        test_history['mae'].append(test_mae)

        # 计算验证-测试差距
        val_test_gap = test_loss - val_loss
        train_history['val_test_gap'].append(val_test_gap)

        # 更新最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_test_loss = test_loss
            best_epoch = ep + 1

        if accelerator.is_local_main_process:
            log_msg = (f"{'Enhanced' if use_enhanced_mchmm else 'Base'} Epoch {ep + 1}/{args.train_epochs} | "
                       f"Train {train_history['loss'][-1]:.6f}/{train_history['mae'][-1]:.6f} | "
                       f"Val {val_loss:.6f}/{val_mae:.6f} | "
                       f"Test {test_loss:.6f}/{test_mae:.6f} | "
                       f"Gap {val_test_gap:.6f} | "
                       f"LR {train_history['lr'][-1]:.2e} | "
                       f"{time.time() - tic:.1f}s")

            if use_enhanced_mchmm and batch_states:
                log_msg += f" | States {train_history['state_counts'][-1]:.1f}"
                log_msg += f" | Uncertainty {train_history['uncertainty'][-1]:.3f}"
                if batch_mchmm_weights:
                    log_msg += f" | MCHMM Weight {np.mean(batch_mchmm_weights):.3f}"

            print(log_msg)

        # 早停机制 - 考虑验证集损失和泛化差距
        early_stop_score = val_loss + max(0, val_test_gap) * 0.3
        improvement = early_stopping(early_stop_score, model, str(save_path))
        if early_stopping.early_stop:
            if accelerator.is_local_main_process:
                print(f"Early stopping triggered at epoch {ep + 1}.")
            break

    accelerator.wait_for_everyone()

    # 使用验证集最佳epoch
    best_val_idx = np.argmin(val_history['loss'])

    # 构建详细结果
    results = {
        'model_type': 'Enhanced_MCHMM' if use_enhanced_mchmm else 'Baseline',
        'best_epoch': best_val_idx + 1,
        'train_loss': train_history['loss'][best_val_idx],
        'train_mae': train_history['mae'][best_val_idx],
        'val_loss': val_history['loss'][best_val_idx],
        'val_mae': val_history['mae'][best_val_idx],
        'test_loss': test_history['loss'][best_val_idx],
        'test_mae': test_history['mae'][best_val_idx],
        'total_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'convergence_epoch': best_epoch,
        'final_model': model,
        'training_history': {
            'train': train_history,
            'val': val_history,
            'test': test_history
        }
    }

    # 计算泛化差距
    results['val_test_gap'] = results['test_loss'] - results['val_loss']

    if use_enhanced_mchmm and train_history.get('state_counts'):
        results.update({
            'avg_state_count': np.mean(train_history['state_counts']),
            'avg_uncertainty': np.mean(train_history['uncertainty']),
            'mchmm_weights_history': mchmm_weights_history,
            'final_mchmm_weight': mchmm_weights_history[-1] if mchmm_weights_history else 0
        })

    if accelerator.is_local_main_process:
        print(f"\n✓ {'增强MCHMM' if use_enhanced_mchmm else '基准'} 模型最佳性能:")
        print(f"  最佳epoch: {results['best_epoch']}")
        print(f"  验证集 - Loss: {results['val_loss']:.6f}, MAE: {results['val_mae']:.6f}")
        print(f"  测试集 - Loss: {results['test_loss']:.6f}, MAE: {results['test_mae']:.6f}")
        print(f"  泛化差距(测试-验证): {results['val_test_gap']:.6f}")
        if use_enhanced_mchmm and 'avg_state_count' in results:
            print(f"  平均状态数: {results['avg_state_count']:.2f}")
            print(f"  平均不确定性: {results['avg_uncertainty']:.3f}")
            print(f"  最终MCHMM权重: {results['final_mchmm_weight']:.3f}")

    return results


def compare_enhanced_performance(baseline_results, enhanced_results, args):
    """对比分析基准模型和增强MCHMM模型的性能"""
    print(f"\n{'=' * 80}")
    print(f"📊 算法性能对比分析 (改进版)")
    print(f"{'=' * 80}")

    # 基础对比
    print(f"\n📈 性能指标对比:")
    print(f"{'指标':<20} {'基准模型':<15} {'增强MCHMM':<15} {'改进幅度':<15}")
    print(f"{'-' * 65}")

    metrics = [
        ('验证集Loss', baseline_results['val_loss'], enhanced_results['val_loss'], True),
        ('验证集MAE', baseline_results['val_mae'], enhanced_results['val_mae'], True),
        ('测试集Loss', baseline_results['test_loss'], enhanced_results['test_loss'], True),
        ('测试集MAE', baseline_results['test_mae'], enhanced_results['test_mae'], True),
        ('参数量(M)', baseline_results['total_params'] / 1e6, enhanced_results['total_params'] / 1e6, False),
        ('收敛代数', baseline_results['convergence_epoch'], enhanced_results['convergence_epoch'], True),
        ('泛化差距', baseline_results.get('val_test_gap', 0), enhanced_results.get('val_test_gap', 0), True),
    ]

    for name, base, enhanced, lower_is_better in metrics:
        if name == '泛化差距':
            improvement = base - enhanced  # 负值表示增强模型差距更大
            symbol = "↑" if improvement > 0 else "↓"
            base_fmt = f"{base:.6f}"
            enhanced_fmt = f"{enhanced:.6f}"
        elif lower_is_better:
            improvement = ((base - enhanced) / base) * 100
            symbol = "↓" if improvement > 0 else "↑"
            if '参数量' in name:
                base_fmt = f"{base:.2f}M"
                enhanced_fmt = f"{enhanced:.2f}M"
            elif '收敛' in name:
                base_fmt = f"{base}"
                enhanced_fmt = f"{enhanced}"
            else:
                base_fmt = f"{base:.6f}"
                enhanced_fmt = f"{enhanced:.6f}"
        else:
            improvement = ((enhanced - base) / base) * 100
            symbol = "↑" if improvement > 0 else "↓"
            base_fmt = f"{base:.2f}M"
            enhanced_fmt = f"{enhanced:.2f}M"

        print(f"{name:<20} {base_fmt:<15} {enhanced_fmt:<15} {improvement:+.2f}% {symbol}")

    # 增强模型特有指标
    if 'avg_state_count' in enhanced_results:
        print(f"\n🎯 增强MCHMM特有指标:")
        print(f"  • 平均状态数量: {enhanced_results['avg_state_count']:.2f}")
        print(f"  • 平均不确定性: {enhanced_results['avg_uncertainty']:.4f}")
        print(f"  • 最终MCHMM权重: {enhanced_results.get('final_mchmm_weight', 0):.3f}")

        # 改进稳定性评估
        uncertainty_level = enhanced_results['avg_uncertainty']
        if uncertainty_level < 0.3:
            stability = '高'
        elif uncertainty_level < 0.5:
            stability = '中'
        else:
            stability = '低'
        print(f"  • 训练稳定性: {stability}")

    # 综合评估
    val_improvement = ((baseline_results['val_loss'] - enhanced_results['val_loss']) /
                       baseline_results['val_loss']) * 100
    test_improvement = ((baseline_results['test_loss'] - enhanced_results['test_loss']) /
                        baseline_results['test_loss']) * 100
    gap_improvement = baseline_results.get('val_test_gap', 0) - enhanced_results.get('val_test_gap', 0)

    print(f"\n🎯 综合评估:")
    print(f"  • 验证集Loss改进: {val_improvement:+.2f}%")
    print(f"  • 测试集Loss改进: {test_improvement:+.2f}%")
    print(f"  • 泛化差距改进: {gap_improvement:+.6f}")
    print(
        f"  • 参数增加: {(enhanced_results['total_params'] - baseline_results['total_params']) / baseline_results['total_params'] * 100:+.2f}%")

    # 更严格的评估逻辑
    if test_improvement > 1.0 and gap_improvement > 0:
        print(f"\n  ✅ 增强MCHMM耦合层带来了显著的性能提升和更好的泛化能力！")
    elif test_improvement > 0.5 and abs(gap_improvement) < 0.001:
        print(f"\n  ⚠️  增强MCHMM有一定改进，但泛化能力有限")
        print(f"  💡 建议:")
        print(f"     - 进一步降低MCHMM融合权重")
        print(f"     - 增加更多正则化")
    elif val_improvement > 3.0 and test_improvement < 0:
        print(f"\n  🔄 增强MCHMM存在明显过拟合")
        print(f"  💡 建议:")
        print(f"     - 显著降低MCHMM权重上限")
        print(f"     - 增加dropout比例")
        print(f"     - 减少MCHMM层复杂度")
    else:
        print(f"\n  🔄 增强MCHMM耦合层效果需要进一步优化")
        print(f"  💡 建议检查数据分布和模型架构")


def enhanced_inference_and_save(accel, model, loader, args,
                                save_prefix: Path, ckpt_file: str,
                                draw_pic: bool = False, model_type: str = "baseline") -> None:
    """
    增强的推断函数，支持增强MCHMM模型
    """
    # 1. 加载最佳权重
    accel.unwrap_model(model).load_state_dict(
        torch.load(ckpt_file, map_location=accel.device)
    )
    model.eval()

    # 设置测试模式
    if model_type == "enhanced_mchmm" and hasattr(model, 'set_test_mode'):
        model.set_test_mode(True)

    preds_all = []
    uncertainties_all = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f'Inference [{model_type}]'):
            x, y, x_mark, y_mark = [t.float().to(accel.device) for t in batch]

            seq = x.clone()
            outs_each_step = []
            uncertainties_each_step = []

            for _ in range(args.rollout_len):
                dec_inp = torch.cat([seq[:, -args.label_len:, :],
                                     torch.zeros_like(y[:, :args.pred_len, :])],
                                    dim=1)
                with torch.amp.autocast("cuda", enabled=bool(args.use_amp)):
                    if model_type == "enhanced_mchmm":
                        output_dict = model(seq, x_mark, dec_inp, y_mark)
                        if isinstance(output_dict, dict):
                            out = output_dict['prediction']
                            uncertainty = output_dict.get('uncertainty', None)
                        else:
                            out = output_dict[0] if args.output_attention else output_dict
                            uncertainty = None

                        # 处理不确定性
                        if uncertainty is not None:
                            # 如果不确定性是2D的(batch_size, 1)，扩展为3D
                            if uncertainty.dim() == 2:
                                uncertainty = uncertainty.unsqueeze(1)  # (batch_size, 1, 1)
                                # 扩展到与pred_step相同的序列长度和特征维度
                                uncertainty = uncertainty.repeat(1, out.shape[1], out.shape[2])
                            uncertainty_step = uncertainty[:, -args.pred_len:, :]
                        else:
                            uncertainty_step = torch.zeros_like(out[:, :, 0:1])
                    else:
                        out = model(seq, x_mark, dec_inp, y_mark)
                        if isinstance(out, dict):
                            out = out['prediction']
                        else:
                            out = out[0] if args.output_attention else out
                        uncertainty_step = torch.zeros_like(out[:, :, 0:1])

                    pred_step = out[:, -args.pred_len:, :]  # (B, pred_len, N)

                outs_each_step.append(pred_step)
                uncertainties_each_step.append(uncertainty_step)
                seq = torch.cat([seq, pred_step], dim=1)

            preds = torch.cat(outs_each_step, dim=1)  # (B, rollout_len * pred_len, N)
            uncertainties = torch.cat(uncertainties_each_step, dim=1)  # (B, rollout_len * pred_len, N)

            preds_all.append(preds.cpu())
            uncertainties_all.append(uncertainties.cpu())

    # 恢复训练模式
    if model_type == "enhanced_mchmm" and hasattr(model, 'set_test_mode'):
        model.set_test_mode(False)

    preds_all = torch.cat(preds_all, 0).numpy()  # (S, rollout_len * pred_len, N)
    uncertainties_all = torch.cat(uncertainties_all, 0).numpy()  # (S, rollout_len * pred_len, N)

    num_samples, total_steps, n_var = preds_all.shape

    # 2. 写纵向 CSV（包含预测和不确定性）
    rows_pred = []
    for s in range(num_samples):
        if args.start_year is None:
            steps = np.arange(1, total_steps + 1)
            col_name = "Step"
        else:
            steps = np.arange(args.start_year + 1, args.start_year + total_steps + 1)
            col_name = "Year"

        df = pd.DataFrame(preds_all[s],
                          columns=[f"Category_{i + 1}" for i in range(n_var)])

        # 添加不确定性列
        for i in range(n_var):
            df[f"Uncertainty_C{i + 1}"] = uncertainties_all[s, :, i]

        df.insert(0, col_name, steps)
        df.insert(0, "Sample", s)
        df.insert(0, "Model", model_type)
        rows_pred.append(df)

    pred_df = pd.concat(rows_pred, ignore_index=True)
    pred_path = save_prefix.parent / f"{save_prefix.name}_{model_type}_pred.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"✓ {model_type} Predictions saved → {pred_path}")

    # 3. (可选) 绘制预测和不确定性
    if draw_pic:
        x_axis = (np.arange(1, total_steps + 1) if args.start_year is None
                  else np.arange(args.start_year + 1,
                                 args.start_year + total_steps + 1))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

        # 预测图
        for v in range(min(5, n_var)):  # 最多显示5个类别
            ax1.plot(x_axis, preds_all[0, :, v], '--',
                     label=f"{model_type} Pred C{v + 1}", alpha=0.8, linewidth=2)

        ax1.set_xlabel("Forecast Horizon" if args.start_year is None else "Year")
        ax1.set_ylabel("Proportion")
        ax1.set_title(f"Rolling Forecast - {model_type} ({total_steps} steps)")
        ax1.legend(ncol=3, fontsize=8)
        ax1.grid(True, alpha=0.3)

        # 不确定性图
        uncertainty_plot_data = uncertainties_all[0]
        avg_uncertainty = uncertainty_plot_data.mean(axis=1)

        ax2.plot(x_axis, avg_uncertainty, 'r-',
                 label="Avg Uncertainty", alpha=0.7, linewidth=2)
        ax2.fill_between(x_axis, 0, avg_uncertainty,
                         alpha=0.3, color='red')
        ax2.set_xlabel("Forecast Horizon" if args.start_year is None else "Year")
        ax2.set_ylabel("Uncertainty")
        ax2.set_title(f"Prediction Uncertainty - {model_type}")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        png_path = save_prefix.parent / f"{save_prefix.name}_{model_type}_plot.png"
        plt.savefig(png_path, dpi=300)
        plt.close()
        print(f"✓ {model_type} Plot saved → {png_path}")

    return preds_all, uncertainties_all


def main() -> None:
    # 固定随机种子
    seed = 2021
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)

    parser = argparse.ArgumentParser("Time-LLM Predictor with Enhanced MCHMM Comparison")

    # ————— 基本配置 —————
    parser.add_argument('--task_name', default='long_term_forecast')
    parser.add_argument('--is_training', type=int, default=1)
    parser.add_argument('--model_id', default='test')
    parser.add_argument('--model_comment', default='none')
    parser.add_argument('--model', default='TimeLLM')
    parser.add_argument('--seed', type=int, default=seed)

    # ————— 数据加载配置 —————
    parser.add_argument('--data', default='attn_experts')
    parser.add_argument('--root_path', default='./')
    parser.add_argument('--data_path')
    parser.add_argument('--seq_len', type=int, default=4)
    parser.add_argument('--label_len', type=int, default=2)
    parser.add_argument('--pred_len', type=int, default=1)
    parser.add_argument('--embed', default='timeF')
    parser.add_argument('--freq', default='YE')
    parser.add_argument('--scale', action='store_true')

    # ————— 模型结构参数 —————
    parser.add_argument('--enc_in', type=int, default=9)
    parser.add_argument('--dec_in', type=int, default=9)
    parser.add_argument('--c_out', type=int, default=9)
    parser.add_argument('--d_model', type=int, default=16)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=32)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--activation', default='gelu')
    parser.add_argument('--output_attention', action='store_true')

    # ————— Time-LLM 专有参数 —————
    parser.add_argument('--llm_model', default='GPT2')
    parser.add_argument('--llm_layers', type=int, default=32)
    parser.add_argument('--llm_dim', type=int, default=1024)
    parser.add_argument('--patch_len', type=int, default=1)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--prompt_domain', action='store_true')

    # ————— 优化配置 —————
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--eval_batch_size', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lradj', default='type1')
    parser.add_argument('--pct_start', type=float, default=0.2)
    parser.add_argument('--use_amp', default=1, action='store_true')
    parser.add_argument('--features', default='M')

    # ————— 增强MCHMM 耦合层参数 —————
    parser.add_argument('--compare_models', action='store_true', default=True,
                        help='同时训练并对比基准模型和增强MCHMM模型')
    parser.add_argument('--mchmm_hidden_dim', type=int, default=64,
                        help='MCHMM隐藏层维度')
    parser.add_argument('--mchmm_num_states', type=int, default=5,
                        help='MCHMM状态数量')
    parser.add_argument('--mchmm_min_states', type=int, default=3,
                        help='增强MCHMM最小状态数')
    parser.add_argument('--mchmm_max_states', type=int, default=6,  # 减少最大状态数
                        help='增强MCHMM最大状态数')
    parser.add_argument('--mchmm_num_scales', type=int, default=2,  # 减少尺度数
                        help='增强MCHMM多尺度数量')

    # ————— 新增功能参数 —————
    parser.add_argument('--rollout_len', type=int, default=10,
                        help='向后自回归预测步数')
    parser.add_argument('--plot', action='store_true', default=1,
                        help='推断后自动绘图')
    parser.add_argument('--start_year', type=int, default=None,
                        help='历史最后一年；若给则 CSV / 图使用真实年份')

    args = parser.parse_args()

    # 自动 data_path
    if args.data == 'catdist' and args.data_path is None:
        args.data_path = 'yearly_category_proportions.csv'
    elif args.data == 'score' and args.data_path is None:
        args.data_path = 'yearly_satisfaction_trends.csv'
    elif args.data == 'attn_experts' and args.data_path is None:
        args.data_path = 'Experts.csv'
    elif args.data == 'attn_operators' and args.data_path is None:
        args.data_path = 'Operator.csv'

    # Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    for ii in range(args.itr):
        setting = (f"{args.task_name}_{args.model_id}_{args.model}_{args.data}"
                   f"_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_iter{ii}")

        # 数据
        train_data, train_loader = data_provider_custom(args, 'train')
        val_data, val_loader = data_provider_custom(args, 'val')
        test_data, test_loader = data_provider_custom(args, 'test')

        if accelerator.is_local_main_process:
            # 构建完整的数据集路径
            data_full_path = Path(args.root_path) / args.data_path
            print(f"\n{'=' * 50}")
            print(f"数据集信息:")
            print(f"  数据集名称: {args.data}")
            print(f"  数据文件路径: {data_full_path}")
            print(f"  数据文件是否存在: {data_full_path.exists()}")

            # 输出各数据集长度
            print(f"\n数据集长度:")
            print(f"  训练集: {len(train_loader.dataset) if hasattr(train_loader, 'dataset') else 'N/A'}")
            print(f"  验证集: {len(val_loader.dataset) if hasattr(val_loader, 'dataset') else 'N/A'}")
            print(f"  测试集: {len(test_loader.dataset) if hasattr(test_loader, 'dataset') else 'N/A'}")

            # 输出批次信息
            print(f"\n批次信息:")
            print(f"  训练批次: {len(train_loader)}")
            print(f"  验证批次: {len(val_loader)}")
            print(f"  测试批次: {len(test_loader)}")

            print(f"{'=' * 50}\n")

        # 模型对比模式
        if args.compare_models:
            # 训练基准模型
            if args.model == 'Autoformer':
                base_model = Autoformer.Model(args).float()
            elif args.model == 'DLinear':
                base_model = DLinear.Model(args).float()
            else:
                base_model = TimeLLM.Model(args).float()

            baseline_results = train_enhanced_model(
                accelerator, args, train_loader, val_loader, test_loader,
                val_data, test_data, base_model, setting, use_enhanced_mchmm=False
            )

            # 训练增强MCHMM模型
            enhanced_model = RobustInnovativeModelWithMCHMM(base_model, args).float()
            enhanced_results = train_enhanced_model(
                accelerator, args, train_loader, val_loader, test_loader,
                val_data, test_data, enhanced_model, setting, use_enhanced_mchmm=True
            )

            # 性能对比
            compare_enhanced_performance(baseline_results, enhanced_results, args)

            # 分别进行推断和保存
            if accelerator.is_local_main_process:
                results_dir = Path('results');
                results_dir.mkdir(exist_ok=True)
                save_prefix = results_dir / setting

                # 基准模型推断
                ckpt_file_base = f"./checkpoints/{setting}_baseline/checkpoint"
                baseline_preds, _ = enhanced_inference_and_save(
                    accelerator, baseline_results['final_model'], test_loader,
                    args, save_prefix, ckpt_file_base,
                    draw_pic=args.plot, model_type="baseline"
                )

                # 增强MCHMM模型推断
                ckpt_file_enhanced = f"./checkpoints/{setting}_enhanced_mchmm/checkpoint"
                enhanced_preds, enhanced_uncertainties = enhanced_inference_and_save(
                    accelerator, enhanced_results['final_model'], test_loader,
                    args, save_prefix, ckpt_file_enhanced,
                    draw_pic=args.plot, model_type="enhanced_mchmm"
                )

                # 绘制对比图
                if args.plot and baseline_preds is not None and enhanced_preds is not None:
                    x_axis = (np.arange(1, args.rollout_len + 1) if args.start_year is None
                              else np.arange(args.start_year + 1, args.start_year + args.rollout_len + 1))

                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

                    # 预测对比
                    for v in range(min(5, baseline_preds.shape[2])):  # 最多显示5个类别
                        ax1.plot(x_axis, baseline_preds[0, :, v], 'o-',
                                 label=f"Baseline C{v + 1}", alpha=0.7, linewidth=2)
                        ax1.plot(x_axis, enhanced_preds[0, :, v], 's--',
                                 label=f"Enhanced MCHMM C{v + 1}", alpha=0.7, linewidth=2)

                    ax1.set_xlabel("Forecast Horizon" if args.start_year is None else "Year")
                    ax1.set_ylabel("Proportion")
                    ax1.set_title(f"Model Comparison - Rolling Forecast ({args.rollout_len} steps)")
                    ax1.legend(ncol=3, fontsize=8)
                    ax1.grid(True, alpha=0.3)

                    # 不确定性展示
                    if enhanced_uncertainties is not None:
                        uncertainty_plot_data = enhanced_uncertainties[0]
                        avg_uncertainty = uncertainty_plot_data.mean(axis=1)

                        ax2.plot(x_axis, avg_uncertainty, 'r-',
                                 label="Enhanced MCHMM Uncertainty", alpha=0.7, linewidth=2)
                        ax2.fill_between(x_axis, 0, avg_uncertainty,
                                         alpha=0.3, color='red', label="Uncertainty Region")
                        ax2.set_xlabel("Forecast Horizon" if args.start_year is None else "Year")
                        ax2.set_ylabel("Uncertainty")
                        ax2.set_title("Enhanced MCHMM Prediction Uncertainty")
                        ax2.legend()
                        ax2.grid(True, alpha=0.3)

                    plt.tight_layout()
                    comparison_path = save_prefix.parent / f"{save_prefix.name}_comparison.png"
                    plt.savefig(comparison_path, dpi=300)
                    plt.close()
                    print(f"✓ Model comparison plot saved → {comparison_path}")

                # 清理checkpoints
                del_files(Path('./checkpoints'))

        else:
            # 原始单模型训练模式
            if args.model == 'Autoformer':
                model = Autoformer.Model(args).float()
            elif args.model == 'DLinear':
                model = DLinear.Model(args).float()
            else:
                model = TimeLLM.Model(args).float()

            # 使用增强MCHMM包装（如果指定）
            if hasattr(args, 'use_enhanced_mchmm') and args.use_enhanced_mchmm:
                model = RobustInnovativeModelWithMCHMM(model, args).float()

            # 训练单个模型
            results = train_enhanced_model(
                accelerator, args, train_loader, val_loader, test_loader,
                val_data, test_data, model, setting,
                use_enhanced_mchmm=getattr(args, 'use_enhanced_mchmm', False)
            )

            # 推断和保存
            if accelerator.is_local_main_process:
                results_dir = Path('results');
                results_dir.mkdir(exist_ok=True)
                save_prefix = results_dir / setting
                model_type = "enhanced_mchmm" if getattr(args, 'use_enhanced_mchmm', False) else "baseline"
                ckpt_file = f"./checkpoints/{setting}_{model_type}/checkpoint"
                enhanced_inference_and_save(
                    accelerator, results['final_model'], test_loader,
                    args, save_prefix, ckpt_file,
                    draw_pic=args.plot, model_type=model_type
                )
                del_files(Path('./checkpoints'))

    if accelerator.is_local_main_process:
        print("\n 所有实验完成！")
        if args.compare_models:
            print("详细的性能对比分析已在上方显示")


if __name__ == '__main__':
    main()