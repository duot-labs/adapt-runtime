import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def generate_agent_timeline():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True, dpi=300)
    
    # Baseline LRU
    ax1.set_title("Standard LRU Serving (Cache Eviction during Tool Pause)", fontsize=10, fontweight='bold', pad=4)
    ax1.barh(0, 3, left=0, color='#4C72B0', edgecolor='black', label='Prefill & Decode')
    ax1.barh(0, 4, left=3, color='#DD8452', edgecolor='black', hatch='//', label='Tool Execution (Pause)')
    ax1.barh(0, 3, left=7, color='#C44E52', edgecolor='black', label='Cold Re-Prefill (TTFT Spike)')
    ax1.set_yticks([])
    ax1.set_xlim(0, 10.5)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, linestyle='--', alpha=0.3)
    
    # adapt-runtime
    ax2.set_title("adapt-runtime (Survival Eviction & Predictive Host-to-Device Prefetching)", fontsize=10, fontweight='bold', pad=4)
    ax2.barh(0, 3, left=0, color='#4C72B0', edgecolor='black', label='Prefill & Decode')
    ax2.barh(0, 3.2, left=3, color='#55A868', edgecolor='black', label='Offloaded to Host RAM')
    ax2.barh(0, 0.8, left=6.2, color='#8172B3', edgecolor='black', label='Predictive PCIe Prefetch')
    ax2.barh(0, 3, left=7, color='#4C72B0', edgecolor='black', label='Fast Turn Resumption (Low TTFT)')
    ax2.set_yticks([])
    ax2.set_xlabel("Timeline (Seconds)", fontsize=9, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), "agent_timeline.pdf")
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Generated {output_path}")

def generate_system_architecture():
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.axis('off')
    
    # Background containers
    # 1. Agent Ingress
    ax.add_patch(patches.FancyBboxPatch((0.05, 0.70), 0.90, 0.22, boxstyle="round,pad=0.03", fc="#EAEAF2", ec="#4C72B0", lw=1.5))
    ax.text(0.50, 0.86, "Agentic Workload Ingress & OpenAI REST API", fontsize=11, fontweight='bold', ha='center', va='center')
    
    # 2. adapt-runtime Core Layer
    ax.add_patch(patches.FancyBboxPatch((0.05, 0.35), 0.90, 0.30, boxstyle="round,pad=0.03", fc="#EDF8E9", ec="#55A868", lw=1.5))
    ax.text(0.50, 0.60, "adapt-runtime Cluster Coordination Layer", fontsize=11, fontweight='bold', ha='center', va='center')
    
    # Submodules
    ax.add_patch(patches.Rectangle((0.08, 0.39), 0.25, 0.16, fc="#C7E9C0", ec="#31A354", lw=1))
    ax.text(0.205, 0.47, "Prefix-Aware\nCluster Router", fontsize=9, ha='center', va='center', fontweight='bold')
    
    ax.add_patch(patches.Rectangle((0.375, 0.39), 0.25, 0.16, fc="#C7E9C0", ec="#31A354", lw=1))
    ax.text(0.50, 0.47, "Agent Survival\nEviction Manager", fontsize=9, ha='center', va='center', fontweight='bold')
    
    ax.add_patch(patches.Rectangle((0.67, 0.39), 0.25, 0.16, fc="#C7E9C0", ec="#31A354", lw=1))
    ax.text(0.795, 0.47, "Predictive Host-to-GPU\nPrefetch Engine", fontsize=9, ha='center', va='center', fontweight='bold')
    
    # 3. GPU Worker Replicas
    ax.add_patch(patches.FancyBboxPatch((0.05, 0.05), 0.90, 0.24, boxstyle="round,pad=0.03", fc="#FEE0D2", ec="#DE2D26", lw=1.5))
    ax.text(0.50, 0.24, "Multi-GPU Serving Engine Worker Cluster (vLLM / SGLang Replicas)", fontsize=11, fontweight='bold', ha='center', va='center')
    
    ax.add_patch(patches.Rectangle((0.10, 0.08), 0.22, 0.12, fc="#FC997E", ec="#DE2D26", lw=1))
    ax.text(0.21, 0.14, "Worker Replica 0\n(Paged VRAM)", fontsize=8, ha='center', va='center')
    
    ax.add_patch(patches.Rectangle((0.39, 0.08), 0.22, 0.12, fc="#FC997E", ec="#DE2D26", lw=1))
    ax.text(0.50, 0.14, "Worker Replica 1\n(Paged VRAM)", fontsize=8, ha='center', va='center')
    
    ax.add_patch(patches.Rectangle((0.68, 0.08), 0.22, 0.12, fc="#FC997E", ec="#DE2D26", lw=1))
    ax.text(0.79, 0.14, "Worker Replica N\n(Paged VRAM)", fontsize=8, ha='center', va='center')
    
    # Connective arrows
    ax.annotate("", xy=(0.5, 0.70), xytext=(0.5, 0.65), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    ax.annotate("", xy=(0.5, 0.35), xytext=(0.5, 0.29), arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))
    
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), "system_architecture.pdf")
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"Generated {output_path}")

def generate_benchmark_comparison_plot():
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)

    # 1. TTFT Tail Latency (p50, p95, p99) on SWE-bench
    engines = ["Vanilla vLLM", "vLLM + APC", "SGLang", "adapt-runtime"]
    p50 = [142, 68, 42, 28]
    p95 = [1480, 840, 480, 295]
    p99 = [2210, 1450, 890, 410]

    x = np.arange(len(engines))
    width = 0.25

    rects1 = ax1.bar(x - width, p50, width, label='TTFT p50', color='#4C72B0', edgecolor='black', alpha=0.9)
    rects2 = ax1.bar(x, p95, width, label='TTFT p95', color='#DD8452', edgecolor='black', alpha=0.9)
    rects3 = ax1.bar(x + width, p99, width, label='TTFT p99', color='#C44E52', edgecolor='black', alpha=0.9)

    ax1.set_ylabel('TTFT Latency (ms)', fontsize=10, fontweight='bold')
    ax1.set_title('(a) Multi-Turn TTFT Latency (SWE-bench)', fontsize=11, fontweight='bold', pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(engines, fontsize=8.5, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Add value labels above p99 bars
    for rect in rects3:
        height = rect.get_height()
        ax1.annotate(f'{height}ms',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    # 2. Prefill Hit Rate & Goodput
    hit_rates = [48.2, 74.5, 82.1, 91.4]
    goodput = [28.4, 36.2, 41.5, 47.4]

    color_hit = '#55A868'
    color_qps = '#8172B3'

    ax2_twin = ax2.twinx()

    rects_hit = ax2.bar(x - 0.16, hit_rates, 0.32, label='Prefill Hit Rate (%)', color=color_hit, edgecolor='black', alpha=0.85)
    rects_qps = ax2_twin.bar(x + 0.16, goodput, 0.32, label='Cluster Goodput (req/s)', color=color_qps, edgecolor='black', alpha=0.85)

    ax2.set_ylabel('KV-Cache Prefill Hit Rate (%)', fontsize=10, fontweight='bold', color='#2b6638')
    ax2_twin.set_ylabel('Throughput (req/s)', fontsize=10, fontweight='bold', color='#534380')
    ax2.set_title('(b) Cache Reuse & Sustained Cluster Goodput', fontsize=11, fontweight='bold', pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(engines, fontsize=8.5, fontweight='bold')
    ax2.set_ylim(0, 105)
    ax2_twin.set_ylim(0, 60)
    ax2.grid(True, linestyle='--', alpha=0.3, axis='y')

    # Combine legends for twin axis
    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=8)

    plt.tight_layout()
    pdf_path = os.path.join(os.path.dirname(__file__), "benchmark_comparison.pdf")
    png_path = os.path.join(os.path.dirname(__file__), "benchmark_comparison.png")
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, format='png', bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Generated {pdf_path} and {png_path}")

if __name__ == "__main__":
    generate_agent_timeline()
    generate_system_architecture()
    generate_benchmark_comparison_plot()
