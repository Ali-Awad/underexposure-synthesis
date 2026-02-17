import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from argparse import ArgumentParser

def get_image_files(directory):
    valid_exts = ('.png', '.jpg', '.jpeg')
    return [f for f in os.listdir(directory) if f.lower().endswith(valid_exts)]

def crop_center(img, target_shape):
    """Crop the center of the image to match the target shape."""
    if len(target_shape) < 2:
        return img
    
    h, w = img.shape[:2]
    target_h, target_w = target_shape[:2]
    
    if h == target_h and w == target_w:
        return img
        
    # If image is smaller than target, we can't crop down to target.
    # But assume we want to match resolutions roughly. 
    # If the user means "crop underexposed to match normal", we first need to know the "normal" resolution.
    # Since we iterate, we should probably pick a reference size from the first Normal image.
    
    start_h = (h - target_h) // 2
    start_w = (w - target_w) // 2
    
    # Handle cases where target is larger (shouldn't happen if we use the smaller one, or if we just resize)
    # But the user asked to CROP.
    if start_h < 0 or start_w < 0:
        # If target is bigger, crop the target to match source? Or just return source?
        # Let's crop the larger one to match the smaller one?
        # The prompt says "crop the underexposed into the same resolution as normal".
        # This implies Normal dictates the resolution.
        # If Underexposed is smaller, we can't crop it to be larger.
        # Let's assume Underexposed is usually larger or same size, or we center crop to min dimensions.
        pass

    return img[start_h:start_h+target_h, start_w:start_w+target_w]

def main():
    parser = ArgumentParser()
    parser.add_argument('--n_images', type=int, default=5, help="Number of images to display per group")
    parser.add_argument('--output', default="input_comparison_grid.png", help="Output filename")
    parser.add_argument('--normal_dir', default="input/normal", help="Directory for normal images")
    parser.add_argument('--underexp_dir', default="input/underexp", help="Directory for underexposed images")
    parser.add_argument('--manual_normal', nargs='*', help="List of specific normal image filenames")
    parser.add_argument('--manual_underexp', nargs='*', help="List of specific underexposed image filenames")
    args = parser.parse_args()

    dirs = {
        "Normal": args.normal_dir,
        "Underexposed": args.underexp_dir
    }

    # Prepare selections (unpaired)
    selections = {}
    normal_shape = None
    
    # Normal Images Selection
    if args.manual_normal:
        # Verify files exist
        normal_files = []
        for f in args.manual_normal:
            # Try to find the file with extension if not provided
            if os.path.exists(os.path.join(args.normal_dir, f)):
                normal_files.append(f)
            else:
                # Try adding extensions
                found = False
                for ext in ['.png', '.jpg', '.jpeg']:
                    if os.path.exists(os.path.join(args.normal_dir, f + ext)):
                        normal_files.append(f + ext)
                        found = True
                        break
                if not found:
                    print(f"Warning: Manual normal file {f} not found.")
    else:
        normal_files = get_image_files(args.normal_dir)
        if normal_files:
            normal_files = random.sample(normal_files, min(len(normal_files), args.n_images))
        else:
            print(f"No images found in {args.normal_dir}")
            return

    selections["Normal"] = normal_files
    
    # Read first normal image to get the reference shape
    if selections["Normal"]:
        first_normal_path = os.path.join(args.normal_dir, selections["Normal"][0])
        try:
            img_ref = mpimg.imread(first_normal_path)
            normal_shape = img_ref.shape
            h, w = normal_shape[:2]
            aspect_ratio = w / h
        except Exception as e:
            print(f"Error reading reference image {first_normal_path}: {e}")
            return
    else:
        print("No normal images selected.")
        return

    # Underexposed Images Selection
    if args.manual_underexp:
        # Verify files exist
        underexp_files = []
        for f in args.manual_underexp:
             # Try to find the file with extension if not provided
            if os.path.exists(os.path.join(args.underexp_dir, f)):
                underexp_files.append(f)
            else:
                # Try adding extensions
                found = False
                for ext in ['.png', '.jpg', '.jpeg']:
                    if os.path.exists(os.path.join(args.underexp_dir, f + ext)):
                        underexp_files.append(f + ext)
                        found = True
                        break
                if not found:
                    print(f"Warning: Manual underexposed file {f} not found.")
    else:
        underexp_files = get_image_files(args.underexp_dir)
        if underexp_files:
            underexp_files = random.sample(underexp_files, min(len(underexp_files), args.n_images))
        else:
             print(f"No images found in {args.underexp_dir}")
             return

    selections["Underexposed"] = underexp_files
    
    # Update n_images to match max selection if manual
    if args.manual_normal or args.manual_underexp:
        args.n_images = max(len(selections["Normal"]), len(selections["Underexposed"]))

    # Configure layout: 2 rows (groups), N columns (images)
    rows = 2 
    cols = args.n_images 
    
    # Figure sizing
    unit_width = 3
    fig_width = unit_width * cols
    fig_height = (unit_width / aspect_ratio) * rows
    
    # Add label width
    left_margin_in = 0.5
    fig_width += left_margin_in

    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), 
                             gridspec_kw={'wspace': 0.01, 'hspace': 0.01})

    if cols == 1:
        axes = axes.reshape(-1, 1)
        
    for r, (label, folder) in enumerate(dirs.items()):
        files = selections[label]
        
        # Add vertical text label at the beginning of the row
        # We can use fig.text or place it relative to the first axes of the row
        # Using text on the left of the first subplot
        
        # Coordinates are in axes fraction (0,0 is bottom-left)
        # We want it to the left of the axes, centered vertically
        ax_first = axes[r, 0]
        
        # To handle rotation and positioning correctly across different aspect ratios:
        # Using ax.text with transform=ax.transAxes
        # x < 0 places it to the left.
        ax_first.text(-0.1, 0.5, label, 
                     transform=ax_first.transAxes,
                     rotation='vertical',
                     va='center', ha='right',
                     fontsize=16)
        
        for c in range(cols):
            ax = axes[r, c]
            
            if c >= len(files):
                ax.axis('off')
                continue
                
            filename = files[c]
            path = os.path.join(folder, filename)
            
            try:
                img = mpimg.imread(path)
                
                # Crop if Underexposed
                if label == "Underexposed" and normal_shape is not None:
                    # Ensure we can crop (image must be at least as big as normal)
                    if img.shape[0] >= normal_shape[0] and img.shape[1] >= normal_shape[1]:
                        img = crop_center(img, normal_shape)
                    else:
                        # If smaller, maybe resize or just center on black background?
                        # Or just show as is (might result in different scale/whitespace)
                        # The prompt asked to crop. If impossible, leave as is.
                        pass
                
                ax.imshow(img)
            except Exception as e:
                print(f"Error reading {path}: {e}")
                ax.text(0.5, 0.5, "Error", ha='center', va='center')
            
            ax.axis('off')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_aspect('equal')

    # Adjust margins
    # We need space on the left for the row labels
    left_margin = left_margin_in / fig_width
    # Ensure we have enough space. Vertical text needs horizontal space.
    
    plt.subplots_adjust(left=left_margin, right=0.99, bottom=0.01, top=0.99, wspace=0.01, hspace=0.01)
    
    plt.savefig(args.output, dpi=300, bbox_inches='tight', pad_inches=0.02)
    print(f"Unpaired grid saved to {args.output}")

if __name__ == "__main__":
    main()
