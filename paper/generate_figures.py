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

if __name__ == "__main__":
    generate_agent_timeline()
    generate_system_architecture()
