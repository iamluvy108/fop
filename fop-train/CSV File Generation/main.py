import os
import csv
import random

# Seed setting for reproducible outputs
random.seed(108)

# Store the root paths of the dataset
faces_path = 'data/faces'
videos_path = 'data/videos'
voices_path = 'data/voices'

# Map each identity to a class label
def get_id_mapping(path):

    # Grab list of all identity folders
    id_folders = os.listdir(path)

    mapping = {}
    id_val = 0

    # Loop through each identity folder
    for id_fld in id_folders:
        # Map current identity folder to a class label
        mapping[id_fld] = id_val
        id_val += 1

    return mapping


# Store the dictionary of all mappings in a variable
mapping = get_id_mapping(faces_path)


# --- IMAGE SAMPLING (HELPER FUNCTION) ---
def get_img_samples(path, k):

    # Check if path exists (safety)
    if not os.path.exists(path):
        return []

    # Grab list all files in the given path
    path_files = os.listdir(path)
    # From the list of path files, store all the image files in a variable as a list
    img_files = [fl for fl in path_files if fl.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Check if there are any image files (safety)
    if not img_files:
        return []

    # Check if there are more than k image files in the directory
    if len(img_files) >= k:
        # Sample k image files from the directory
        img_samples = random.sample(img_files, k)

    else:
        # Sample k image files from the directory, but with replacement
        img_samples = random.choices(img_files, k)

    return [os.path.join(path, img).replace('\\', '/') for img in img_samples]


# --- ENGLISH PARTITIONING ---
def partition_en_videos(path, mapping):

    """Create an empty list of all English videos (as paths) on which to train,
    and another empty list of all English videos (as paths) on which to test"""
    en_train_video_paths = []
    en_test_video_paths = []

    # Loop through each identity in the mapping
    for id_fld in sorted(mapping.keys()):
        # Store the corresponding class label in a variable
        class_label = mapping[id_fld]
        # Declare a path to the "English" folder within the current identity
        en_lang_path = os.path.join(path, id_fld, 'English').replace('\\', '/')

        # Check if a path to the "English" folder within the current identity exists (safety)
        if not os.path.exists(en_lang_path):
            continue

        # Grab a list of YouTube Tag (YT) folders within the "English" folder of the current identity
        yt_folders = os.listdir(en_lang_path)
        # Grab the number of YT folders within the "English" folder
        yt_folders_count = len(yt_folders)

        # Check if there are 2 or more YT folders within the "English" folder of the current identity
        if yt_folders_count >= 2:
            # Sample one YT folder for testing
            yt_folder_sample_for_testing = random.choice(yt_folders)
            # Grab a list of all YT folders (excluding the test YT folder) for training
            yt_folder_samples_for_training = [yt_fld for yt_fld in yt_folders if yt_fld != yt_folder_sample_for_testing]

            # Grab the path to the YT folder which will be used for testing
            full_yt_folder_sample_test_path = os.path.join(en_lang_path, yt_folder_sample_for_testing).replace('\\', '/')
            """Append a tuple which contains both the class label of the current identity
            and the corresponding full path to the YT folder which will be used for testing"""
            en_test_video_paths.append((class_label, full_yt_folder_sample_test_path))

            # Loop through the YT folders that will be used for training
            for yt_fld_smpl in yt_folder_samples_for_training:
                # Grab the full path to the YT folder within the current identity and store it in a variable
                full_yt_fld_smpl_train_path = os.path.join(en_lang_path, yt_fld_smpl).replace('\\', '/')
                """Append a tuple which contains both the class label of the current identity
                and the corresponding full path to the YT folder which will be used for training"""
                en_train_video_paths.append((class_label, full_yt_fld_smpl_train_path))

        # Check if there is exactly one YT folder within the "English" folder of the current identity
        elif yt_folders_count == 1:
            # Grab this folder and store it in a variable
            yt_folder_sample_for_training = yt_folders[0]
            # Force this singleton folder into the training partition and grab its full path
            full_yt_folder_sample_train_path = os.path.join(en_lang_path, yt_folder_sample_for_training).replace('\\', '/')
            """Append a tuple which contains both the class label of the current identity
            and the corresponding full path to the YT folder which will be used for training"""
            en_train_video_paths.append((class_label, full_yt_folder_sample_train_path))

    return en_train_video_paths, en_test_video_paths


# Initialize the training and testing partitions (ENGLISH)
en_train_video_paths, en_test_video_paths = partition_en_videos(voices_path, mapping)

# --- ENGLISH ROW GENERATION ---
"""Create an empty list of all English videos (as paths) on which to train 1-pair,
another empty list of all English videos (as paths) on which to train 5-pairs,
and another empty list of all English videos (as paths) on which to train 10-pairs"""
train_rows_1 = []
train_rows_5 = []
train_rows_10 = []

# Loop through all the complete paths to the YT folders designated for training
for entry in en_train_video_paths:
    """Store the class label and full YT folder path from the current entry's tuple
    in their respective variables"""
    class_label = entry[0]
    voice_fld_path = entry[1]

    # Grab the full path to the YT folder of the "faces" directory
    face_fld_path = voice_fld_path.replace('voices', 'faces')

    # Check if the current path to the YT folder of the "faces" directory exists (safety)
    if not os.path.exists(face_fld_path):
        continue

    # Grab a list of all audio files stored in the current entry's YT folder of the "voices" directory
    voice_files = os.listdir(voice_fld_path)

    # Loop through all audio files in the current entry's YT folder of the "voices" directory
    for audio in voice_files:
        # For simplicity, we will only accept audio files of the ".wav" format
        if not audio.endswith('.wav'):
            continue

        # Declare the full path to the audio file of the "voices" directory
        full_audio_path = os.path.join(voice_fld_path, audio).replace('\\', '/')

        # 1-PAIR ----------------------------------------------------------------------------------------------
        # Sample exactly 1 face image from the YT folder of the current entry's "faces" directory path
        img_files_1 = get_img_samples(face_fld_path, 1)

        # Check if at least one image was sampled from the list of image files
        if img_files_1:
            """Append, as a list, to the "train_rows_1" list the current entry's
            class label, the full path to the identity's audio, and the full path
            to the identity's image file"""
            train_rows_1.append([class_label, full_audio_path] + img_files_1)
        # -----------------------------------------------------------------------------------------------------

        # =====================================================================================================

        # 5-PAIR ----------------------------------------------------------------------------------------------
        # Sample exactly 5 face images from the YT folder of the current entry's "faces" directory path
        img_files_5 = get_img_samples(face_fld_path, 5)

        # Loop through the image files that were just now sampled from the list of image files
        for face_img in img_files_5:
            """Append, as a list, to the "train_rows_5" list the current entry's
            class label, the full path to the identity's audio, and the full path
            to the identity's current image file (this is repeated for all the 5 image files)"""
            train_rows_5.append([class_label, full_audio_path, face_img])
        # -----------------------------------------------------------------------------------------------------

        # =====================================================================================================

        # 10-PAIR ----------------------------------------------------------------------------------------------
        # Sample exactly 10 face images from the YT folder of the current entry's "faces" directory path
        img_files_10 = get_img_samples(face_fld_path, 10)

        # Loop through the image files that were just now sampled from the list of image files
        for face_img in img_files_10:
            """Append, as a list, to the "train_rows_10" list the current entry's
            class label, the full path to the identity's audio, and the full path
            to the identity's current image file (this is repeated for all the 10 image files)"""
            train_rows_10.append([class_label, full_audio_path, face_img])
        # -----------------------------------------------------------------------------------------------------

        # =====================================================================================================

# --- ENGLISH TEST ROWS ---
en_test_rows = []

# Loop through all the complete paths to the YT folders designated for testing
for entry in en_test_video_paths:
    """Store the class label and full YT folder path from the current entry's tuple
    in their respective variables"""
    class_label = entry[0]
    voice_fld_path = entry[1]

    # Declare the full path to the audio file of the "faces" directory
    face_fld_path = voice_fld_path.replace('voices', 'faces')

    # Check if the current path to the YT folder of the "faces" directory exists (safety)
    if not os.path.exists(face_fld_path):
        continue

    # Grab a list of all audio files stored in the current entry's YT folder of the "voices" directory
    voice_files = os.listdir(voice_fld_path)

    # Loop through all audio files in the current entry's YT folder of the "voices" directory
    for audio in voice_files:
        # For simplicity, we will only accept audio files of the ".wav" format
        if not audio.endswith('.wav'):
            continue

        # Declare the full path to the audio file of the "voices" directory
        full_audio_path = os.path.join(voice_fld_path, audio).replace('\\', '/')
        # Sample exactly 1 face image from the YT folder of the current entry's "faces" directory path
        img_files_1 = get_img_samples(face_fld_path, 1)

        # Check if at least one image was sampled from the list of image files
        if img_files_1:
            """Append, as a list, to the "en_test_rows" list the current entry's
            class label, the full path to the identity's audio, and the full path
            to the identity's image file"""
            en_test_rows.append([class_label, full_audio_path] + img_files_1)


# --- GERMAN PARTITIONING ---
def partition_de_videos(path, mapping):

    """Create an empty list of all German videos (as paths) on which to perform an evaluation,
    and an empty list of all German videos (as paths) on which to test"""
    de_val_video_paths = []
    de_test_video_paths = []

    # Loop through each identity in the mapping
    for id_fld in sorted(mapping.keys()):
        # Store the corresponding class label in a variable
        class_label = mapping[id_fld]
        # Declare a path to the "German" folder within the current identity
        de_lang_path = os.path.join(path, id_fld, 'German').replace('\\', '/')

        # Check if a path to the "German" folder within the current identity exists (safety)
        if not os.path.exists(de_lang_path):
            continue

        # Grab a list of YouTube Tag (YT) folders within the "German" folder of the current identity
        yt_folders = os.listdir(de_lang_path)
        # Grab the number of YT folders within the "German" folder
        yt_folders_count = len(yt_folders)

        # Check if there are less than 2 YT folders within the "German" folder of the current identity
        if yt_folders_count < 2:
            continue

        # Check if there are 2 or more YT folders within the "German" folder of the current identity
        elif yt_folders_count >= 2:
            # Randomize the order of videos
            random.shuffle(yt_folders)

            # Grab the path to the YT folder which will be used for performing evaluation
            de_val_full_path = os.path.join(de_lang_path, yt_folders[0]).replace('\\', '/')
            """Append a tuple which contains both the class label of the current identity
            and the corresponding full path to the YT folder which will be used for performing evaluation"""
            de_val_video_paths.append((class_label, de_val_full_path))

            # Grab a list of all the remaining YT folders to be used for testing
            remaining_yt_folders = yt_folders[1:]

            # Loop through the list of all the remaining YT folders
            for yt_fld_sampl in remaining_yt_folders:
                # Grab the path to the YT video which will be used for testing
                de_test_full_path = os.path.join(de_lang_path, yt_fld_sampl).replace('\\', '/')
                """Append a tuple which contains both the class label of the current identity
                and the corresponding full path to the YT folder which will be used for testing"""
                de_test_video_paths.append((class_label, de_test_full_path))

    return de_val_video_paths, de_test_video_paths


# Initialize the training and testing partitions (GERMAN)
de_val_video_paths, de_test_video_paths = partition_de_videos(voices_path, mapping)

# --- GERMAN ROW GENERATION ---
"""Create an empty list of all German videos (as paths) on which to perform evaluation,
and another empty list of all English videos (as paths) on which to test"""
de_val_rows = []
de_test_rows = []

def process_german_rows(video_path_list, target_list):

    # Loop through all the complete paths to the YT folders designated for training
    for entry in video_path_list:
        """Store the class label and full YT folder path from the current entry's tuple
        in their respective variables"""
        class_label = entry[0]
        voice_fld_path = entry[1]

        # Grab the full path to the YT folder of the "faces" directory
        face_fld_path = voice_fld_path.replace('voices', 'faces')

        # Check if the current path to the YT folder of the "faces" directory exists (safety)
        if not os.path.exists(face_fld_path):
            continue

        # Grab a list of all audio files stored in the current entry's YT folder of the "voices" directory
        voice_files = os.listdir(voice_fld_path)

        # Loop through all audio files in the current entry's YT folder of the "voices" directory
        for audio in voice_files:
            # For simplicity, we will only accept audio files of the ".wav" format
            if not audio.endswith('.wav'):
                continue

            # Declare the full path to the audio file of the "voices" directory
            full_audio_path = os.path.join(voice_fld_path, audio).replace('\\', '/')
            # Sample exactly 1 face image from the YT folder of the current entry's "faces" directory path
            img_files_1 = get_img_samples(face_fld_path, 1)

            # Check if at least one image was sampled from the list of image files
            if img_files_1:
                """Append, as a list, to the "target_list" list the current entry's
                class label, the full path to the identity's audio, and the full path
                to the identity's image file"""
                target_list.append([class_label, full_audio_path] + img_files_1)


# Initialize the evaluation and testing partitions (GERMAN)
process_german_rows(de_val_video_paths, de_val_rows)
process_german_rows(de_test_video_paths, de_test_rows)


# --- CSV SAVING (HELPER FUNCTION) ---
def save_csv(filename, data_list):

    if len(data_list) == 0:
        print(f"Skipping {filename} (empty)")
        return

    row = data_list[0]
    k = len(row) - 2

    header = ['Class_ID', 'Audio_Path']

    for i in range(k):
        header.append(f'Face_Path_{i + 1}')

    with open(filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data_list)

        print(f'{filename} saved with {len(data_list)} samples.')


# Save CSV files
save_csv("train_english_1pair.csv", train_rows_1)
save_csv("train_english_5pair.csv", train_rows_5)
save_csv("train_english_10pair.csv", train_rows_10)
save_csv("test_english.csv", en_test_rows)
save_csv("val_german.csv", de_val_rows)
save_csv("test_german.csv", de_test_rows)