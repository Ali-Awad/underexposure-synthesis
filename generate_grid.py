import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from argparse import ArgumentParser

def main():
    parser = ArgumentParser()
    parser.add_argument('--n_images', type=int, default=5, help="Number of images to display")
    parser.add_argument('--output', default="comparison_grid.png", help="Output filename")
    args = parser.parse_args()

    dirs = {
        "Normal (Input)": "input/normal",
        "GGM": "fitv1/v1",
        "DLM": "fitv2/v2",
        "PDFO": "fitv3/v3"
    }

    # Get common files
    files_sets = [set(os.listdir(d)) for d in dirs.values()]
    common_files = set.intersection(*files_sets)
    common_files = [f for f in common_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not common_files:
        print("No common image files found across all directories.")
        return

    # Select random files
    selected_files = random.sample(common_files, min(len(common_files), args.n_images))

    # Get aspect ratio from the first image to minimize whitespace
    first_path = os.path.join(dirs["Normal (Input)"], selected_files[0])
    try:
        img_sample = mpimg.imread(first_path)
        h, w = img_sample.shape[:2]
        aspect_ratio = w / h
    except Exception as e:
        print(f"Error reading sample image {first_path}: {e}")
        aspect_ratio = 1.0  # Default to square if read fails

    # Create figure
    rows = len(selected_files)
    cols = len(dirs)
    
    # Set figure size based on image aspect ratio to fill subplots
    unit_width = 3
    fig_width = unit_width * cols
    fig_height = (unit_width / aspect_ratio) * rows
    
    # Add extra height for titles
    title_height_in = 0.3
    fig_height += title_height_in

    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), 
                             gridspec_kw={'wspace': 0.01, 'hspace': 0.01})
    
    # Handle single row case where axes is 1D
    if rows == 1:
        axes = axes.reshape(1, -1)

    col_names = list(dirs.keys())

    for r, filename in enumerate(selected_files):
        for c, (label, folder) in enumerate(dirs.items()):
            ax = axes[r, c]
            path = os.path.join(folder, filename)
            try:
                img = mpimg.imread(path)
                ax.imshow(img, aspect='auto') # aspect='auto' or just rely on correct figsize. 'auto' might distort if figsize is off.
                # If we calculated figsize correctly, 'equal' (default) should work and fill the space.
                # But to be safe against minor rounding errors or differing image sizes:
                # ax.imshow(img) uses default aspect='equal'.
                # If we want to FORCE no whitespace even if aspect ratio differs slightly, use aspect='auto'.
                # But 'auto' distorts. Better stick to 'equal' and trust our figsize calculation.
                # However, let's just re-read the image to show it.
                ax.imshow(img)
            except Exception as e:
                print(f"Error reading {path}: {e}")
                ax.text(0.5, 0.5, "Error", ha='center', va='center')
            
            ax.axis('off')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_aspect('equal') # Ensure no distortion
            
            # Add column titles on the first row
            if r == 0:
                ax.set_title(label, fontsize=16, pad=10)

    # Adjust margins manually
    # We want the plots to touch.
    # top margin must accommodate titles.
    # 1 - (title_height_in / fig_height) approx top
    
    top_margin = 1.0 - (title_height_in / fig_height)
    # Ensure top_margin is valid (e.g., if fig_height is small)
    if top_margin < 0.8: top_margin = 0.9 # fallback
    
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=top_margin, wspace=0.01, hspace=0.01)
    
    plt.savefig(args.output, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Grid image saved to {args.output}")

if __name__ == "__main__":
    main()
