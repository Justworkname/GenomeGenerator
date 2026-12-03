import matplotlib
matplotlib.use('Agg')  # no display needed — saves to file, works over SSH
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import json
from pathlib import Path

# Maps each plot colour to its darker trend-line equivalent
_DARK = {
    'b':          'navy',
    'g':          'darkgreen',
    'r':          'darkred',
    'm':          'purple',
    'c':          'darkcyan',
    'orange':     'darkorange',
    'royalblue':  'navy',
    'darkorange': 'saddlebrown',
    'gray':       'black',
}


class TrainingLogger:
    """
    Logs training metrics and saves a live-updating plot every time .save() is called.

    Tracks:
        - Sequence loss + perplexity
        - Sequence accuracy
        - Structural losses (struct, contact)
        - Regularisation losses (rep, div)
        - Gumbel-ESMFold RMSD + hard residue RMSD (mean & max)
        - Learning rate

    Usage:
        logger = TrainingLogger(save_dir="New_Models")
        logger.log(step, avgs, lr)   # call at every print_every
        logger.save()                # saves plot + JSON to save_dir
    """

    def __init__(self, save_dir="New_Models"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        _empty = {
            'step':               [],
            'seq_loss':           [],
            'perplexity':         [],
            'seq_acc':            [],
            'struct_loss':        [],
            'contact_loss':       [],
            'rep_loss':           [],
            'div_loss':           [],
            'gumbel_rmsd':        [],
            'hard_residue_mean':  [],
            'hard_residue_max':   [],
            'lr':                 [],
        }
        _eval_empty = {
            'eval_step':       [],
            'seq_recovery':    [],
            'eval_rmsd':       [],
            'eval_tm':         [],
            'eval_plddt':      [],
            'eval_ub_tm':      [],
            'eval_ub_rmsd':    [],
        }
        log_path = self.save_dir / "training_log.json"
        if log_path.exists():
            try:
                with open(log_path) as f:
                    loaded = json.load(f)
                # Keep any keys from _empty that are missing in the loaded file
                # (handles the case where new metrics were added since last run)
                self.history = {k: loaded.get(k, []) for k in _empty}
                last_step = self.history['step'][-1] if self.history['step'] else 0
                print(f"[TrainingLogger] Resumed from {log_path} "
                      f"({len(self.history['step'])} entries, last step {last_step})")
            except Exception as e:
                print(f"[TrainingLogger] Could not load existing log ({e}), starting fresh")
                self.history = _empty
        else:
            self.history = _empty
        log_eval_path = self.save_dir / "eval_log.json"
        if log_eval_path.exists():
            try:
                with open(log_eval_path) as f:
                    loaded_eval = json.load(f)
                self.eval_history = {k: loaded_eval.get(k, []) for k in _eval_empty}
            except Exception:
                self.eval_history = _eval_empty
        else:
            self.eval_history = _eval_empty

    def log(self, step: int, avgs: dict, lr: float):
        self.history['step'].append(step)
        self.history['lr'].append(lr)
        for key in avgs:
            if key in self.history:
                self.history[key].append(avgs[key])
    def log_eval(self, step: int, metrics: dict):
        self.eval_history['eval_step'].append(step)
        for key in metrics:
            if key in self.eval_history:
                self.eval_history[key].append(metrics[key])
    def save(self):
        self._save_plot()
        self._save_json()

    def _save_json(self):
        out = self.save_dir / "training_log.json"
        with open(out, 'w') as f:
            json.dump(self.history, f, indent=2)
        eval_out = self.save_dir / "eval_log.json"
        with open(eval_out, 'w') as f:
            json.dump(self.eval_history, f, indent=2)

    def _save_plot(self):
        steps = self.history['step']
        if len(steps) < 2:
            return

        fig = plt.figure(figsize=(18, 16))
        fig.suptitle("Training Progress", fontsize=14, fontweight='bold')
        gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

        def _smooth(vals, frac=0.2):
            w = max(1, len(vals) // max(1, int(1 / frac)))
            return [
                sum(vals[max(0, i - w):i + 1]) / len(vals[max(0, i - w):i + 1])
                for i in range(len(vals))
            ]

        def _plot(ax, key, title, colour, ylabel=None, log_scale=False):
            vals = self.history.get(key, [])
            if not vals:
                ax.set_visible(False)
                return
            s = steps[:len(vals)]
            dark = _DARK.get(colour, 'black')

            ax.plot(s, vals, color=colour, linewidth=1.2, alpha=0.6, label='raw')
            ax.plot(s, _smooth(vals), color=dark, linewidth=2.0,
                    linestyle='--', alpha=0.9, label='trend')

            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_xlabel("Step", fontsize=8)
            if ylabel:
                ax.set_ylabel(ylabel, fontsize=8)
            if log_scale:
                pos_vals = [v for v in vals if v > 0]
                if pos_vals:
                    ax.set_yscale('log')
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6)
            ax.annotate(f"{vals[-1]:.4f}",
                        xy=(s[-1], vals[-1]),
                        xytext=(-4, 6), textcoords='offset points',
                        fontsize=7, ha='right', color=dark)

        # Row 0: sequence metrics
        _plot(fig.add_subplot(gs[0, 0]), 'seq_loss',   'Sequence Loss (CE)',  'b',         'Loss')
        _plot(fig.add_subplot(gs[0, 1]), 'perplexity', 'Perplexity',          'royalblue', 'Perplexity', log_scale=True)
        _plot(fig.add_subplot(gs[0, 2]), 'seq_acc',    'Sequence Accuracy',   'g',         'Accuracy')

        # Row 1: structural metrics
        _plot(fig.add_subplot(gs[1, 0]), 'struct_loss',        'Structural Proxy Loss',         'orange',     'Loss')
        _plot(fig.add_subplot(gs[1, 1]), 'contact_loss',       'Contact Map Loss',              'darkorange', 'Loss')
        _plot(fig.add_subplot(gs[1, 2]), 'gumbel_rmsd',        'Gumbel-ESMFold RMSD',           'r',          'Loss')

        # Row 2: regularisation + RMSD + LR
        _plot(fig.add_subplot(gs[2, 0]), 'rep_loss', 'Repetition Penalty', 'm', 'Loss')

        eval_steps = self.eval_history.get('eval_step', [])
        if eval_steps:
            ax_sr = fig.add_subplot(gs[3, 0])
            sr = self.eval_history.get('seq_recovery', [])
            if sr:
                ax_sr.plot(eval_steps[:len(sr)], sr, color='g', linewidth=1.5, marker='o', markersize=3)
                ax_sr.set_title('Sequence Recovery (eval)', fontsize=10, fontweight='bold')
                ax_sr.set_xlabel('Step', fontsize=8)
                ax_sr.set_ylabel('Recovery', fontsize=8)
                ax_sr.set_ylim(0, 1)
                ax_sr.grid(True, alpha=0.3)
                ax_sr.tick_params(labelsize=7)

            ax_tm = fig.add_subplot(gs[3, 1])
            tm_vals = self.eval_history.get('eval_tm', [])
            ub_tm_vals = self.eval_history.get('eval_ub_tm', [])
            if tm_vals:
                ax_tm.plot(eval_steps[:len(tm_vals)], tm_vals, color='b', linewidth=1.5,
                        marker='o', markersize=3, label='model')
            if ub_tm_vals:
                ax_tm.plot(eval_steps[:len(ub_tm_vals)], ub_tm_vals, color='gray',
                        linewidth=1.5, linestyle='--', marker='x', markersize=3, label='upper bound')
            ax_tm.set_title('TM-score vs Crystal (eval)', fontsize=10, fontweight='bold')
            ax_tm.set_xlabel('Step', fontsize=8)
            ax_tm.set_ylabel('TM-score', fontsize=8)
            ax_tm.set_ylim(0, 1)
            ax_tm.grid(True, alpha=0.3)
            ax_tm.legend(fontsize=6)
            ax_tm.tick_params(labelsize=7)

            ax_rmsd = fig.add_subplot(gs[3, 2])
            rmsd_vals = self.eval_history.get('eval_rmsd', [])
            ub_rmsd_vals = self.eval_history.get('eval_ub_rmsd', [])
            if rmsd_vals:
                ax_rmsd.plot(eval_steps[:len(rmsd_vals)], rmsd_vals, color='r', linewidth=1.5,
                            marker='o', markersize=3, label='model')
            if ub_rmsd_vals:
                ax_rmsd.plot(eval_steps[:len(ub_rmsd_vals)], ub_rmsd_vals, color='gray',
                            linewidth=1.5, linestyle='--', marker='x', markersize=3, label='upper bound')
            ax_rmsd.set_title('RMSD vs Crystal (eval)', fontsize=10, fontweight='bold')
            ax_rmsd.set_xlabel('Step', fontsize=8)
            ax_rmsd.set_ylabel('RMSD (Å)', fontsize=8)
            ax_rmsd.grid(True, alpha=0.3)
            ax_rmsd.legend(fontsize=6)
            ax_rmsd.tick_params(labelsize=7)

        # RMSD panel — mean and max overlaid on same axes
        ax_rmsd = fig.add_subplot(gs[2, 1])
        mean_vals = self.history.get('hard_residue_mean', [])
        max_vals  = self.history.get('hard_residue_max',  [])
        if mean_vals:
            s = steps[:len(mean_vals)]
            ax_rmsd.plot(s, mean_vals, color='c', linewidth=1.2, alpha=0.6, label='mean')
            ax_rmsd.plot(s, _smooth(mean_vals), color='darkcyan',
                         linewidth=2.0, linestyle='--', alpha=0.9)
        if max_vals:
            s = steps[:len(max_vals)]
            ax_rmsd.plot(s, max_vals, color='steelblue', linewidth=1.0,
                         alpha=0.5, linestyle=':', label='max')
        ax_rmsd.set_title('Hard Residue RMSD', fontsize=10, fontweight='bold')
        ax_rmsd.set_xlabel('Step', fontsize=8)
        ax_rmsd.set_ylabel('RMSD (Å)', fontsize=8)
        ax_rmsd.tick_params(labelsize=7)
        ax_rmsd.grid(True, alpha=0.3)
        ax_rmsd.legend(fontsize=6)

        # LR panel
        ax_lr = fig.add_subplot(gs[2, 2])
        lr_vals = self.history['lr']
        if lr_vals:
            ax_lr.plot(steps[:len(lr_vals)], lr_vals, color='gray', linewidth=1.2)
            ax_lr.set_title('Learning Rate', fontsize=10, fontweight='bold')
            ax_lr.set_xlabel('Step', fontsize=8)
            ax_lr.set_yscale('log')
            ax_lr.tick_params(labelsize=7)
            ax_lr.grid(True, alpha=0.3)

        out = self.save_dir / "training_progress.png"
        fig.savefig(out, dpi=120, bbox_inches='tight')
        plt.close(fig)