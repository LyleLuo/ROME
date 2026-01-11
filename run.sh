#!/bin/bash

# Absolute path: executable file
EXECUTABLE="/home/rapids/AE/ROME/build/bin/rome"

# Directory to traverse
MTX_DIR="/home/rapids/AE/mtx/"

# Check if executable exists
if [[ ! -x "$EXECUTABLE" ]]; then
    echo "Error: Executable $EXECUTABLE not found or not executable."
    exit 1
fi

# Check if directory exists
if [[ ! -d "$MTX_DIR" ]]; then
    echo "Error: Directory $MTX_DIR does not exist."
    exit 1
fi


# Dynamically generate log file name
LOG_FILE="./rome.txt"

# Clear log file (comment out this line if you don't want to overwrite logs)
> "$LOG_FILE"

echo "Starting execution ${i}. Logs will be saved to $LOG_FILE."

# Traverse all files in the directory
for FILE in "$MTX_DIR"*; do
    if [[ -f "$FILE" ]]; then
        # Convert file path to absolute path
        ABS_PATH=$(readlink -f "$FILE")
        
        echo "Processing file: $ABS_PATH" | tee -a "$LOG_FILE"
        
        # Execute program and log output and errors
        OMP_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=1 "$EXECUTABLE" "$ABS_PATH" ignore >> "$LOG_FILE" 2>&1
        
        # Check execution result
        if [[ $? -eq 0 ]]; then
            echo "Successfully processed $ABS_PATH" | tee -a "$LOG_FILE"
            echo "" | tee -a "$LOG_FILE"
        else
            echo "Error processing $ABS_PATH" | tee -a "$LOG_FILE"
        fi
    else
        echo "Skipping non-file: $FILE" | tee -a "$LOG_FILE"
    fi
done

echo "Execution ${i} complete. Logs saved to $LOG_FILE."
echo ""


echo "All executions completed."