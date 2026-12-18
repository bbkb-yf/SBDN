class AdaptiveKLWeight:
    def __init__(self, initial_weight=1e-6, target_ratio=0.1,
                 min_weight=1e-8, max_weight=1e-3,
                 adjustment_rate=0.1):
        self.weight = initial_weight
        self.target_ratio = target_ratio
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.adjustment_rate = adjustment_rate
        self.history = {'weight': [], 'ratio': []}

    def update(self, recon_loss, kl_loss):
        """根据当前损失更新KL权重"""
        if kl_loss > 0:
            # 计算当前KL贡献和总损失
            current_kl_contribution = self.weight * kl_loss
            total_loss_estimate = recon_loss + current_kl_contribution

            if total_loss_estimate > 0:
                current_ratio = current_kl_contribution / total_loss_estimate

                # 记录历史
                self.history['weight'].append(self.weight)
                self.history['ratio'].append(current_ratio)

                # 计算调整因子
                ratio_diff = current_ratio / self.target_ratio

                if ratio_diff < 0.5:  # KL占比太低
                    # 快速增加权重
                    adjustment = 1 + 2 * self.adjustment_rate
                elif ratio_diff < 0.8:  # KL占比略低
                    adjustment = 1 + self.adjustment_rate
                elif ratio_diff > 2.0:  # KL占比太高
                    # 快速减小权重
                    adjustment = 1 - 2 * self.adjustment_rate
                elif ratio_diff > 1.2:  # KL占比略高
                    adjustment = 1 - self.adjustment_rate
                else:  # 在理想范围内
                    adjustment = 1.0

                # 应用调整
                new_weight = self.weight * adjustment

                # 限制权重范围
                self.weight = max(self.min_weight, min(self.max_weight, new_weight))

    def get_weight(self):
        return self.weight

    def get_current_ratio(self):
        """获取最近一次计算的KL占比"""
        if self.history['ratio']:
            return self.history['ratio'][-1]
        return 0

    def plot_history(self):
        """绘制权重和占比历史"""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.history['weight'])
        plt.title('KL Weight History')
        plt.xlabel('Step')
        plt.ylabel('Weight')
        plt.yscale('log')

        plt.subplot(1, 2, 2)
        plt.plot([r * 100 for r in self.history['ratio']])
        plt.title('KL Ratio History (%)')
        plt.xlabel('Step')
        plt.ylabel('Percentage')
        plt.axhline(y=5, color='r', linestyle='--', label='5% threshold')
        plt.axhline(y=20, color='r', linestyle='--', label='20% threshold')

        plt.tight_layout()
        plt.show()