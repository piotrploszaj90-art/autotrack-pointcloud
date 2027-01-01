# Complete Guide to the AutoTrack Point Cloud Add-on

This guide explains step by step how to use the add-on for camera tracking and wall detection in Blender. It is written for first-time users.

Note: The add-on interface is currently in Polish.

---

## 1. What It Does and What You Need

AutoTrack Point Cloud is a free add-on for Blender that allows you to turn a regular video recorded with a phone or camera into a 3D scene with a single click. During processing, the add-on tracks camera motion, creates a point cloud, builds a detailed depth mesh using artificial intelligence, and automatically detects the floor, ceiling, and walls.

### Requirements:
* **Blender:** Version 5.2 or newer.
* **Operating System:** The add-on has only been tested on Linux with Blender 5.3. It has not been tested on Windows or macOS yet.
* **COLMAP:** Recommended free program that calculates camera motion more accurately. Without it, the add-on will use Blender's tracker.
* **Disk Space:** Several GB of free space for temporary video frames and the depth model. More for long videos.
* **Graphics Card:** Speeds up calculations, but is not mandatory. Without it, everything takes longer.

---

## 2. How to Download the Add-on

1. Go to the official release page of the add-on on GitHub: [https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest).
2. Download the ZIP file with the add-on package (the name looks like this: `autotrack_pointcloud-1.6.0.zip`, the number may be newer).
3. **Important:** Do not unpack the downloaded ZIP file. Blender must install it in its untouched format.
4. *Note:* Do not download the "Source code (zip)" link, as it contains raw source code intended for developers, not a ready add-on installer.

---

## 3. Installation in Blender, Updating, and Uninstallation

### Step-by-Step Installation:
1. Launch Blender.
2. Open preferences: select **Edit > Preferences** from the menu.
3. Go to the **Add-ons** tab and click the **Install from Disk...** button. If it is not visible, open the small menu with the arrow in the top right corner of the window.
4. Point to the downloaded ZIP file with the add-on and confirm.
5. In the add-on list, search for **AutoTrack** and check if the box next to it is selected.

### Updating to a New Version:
1. Download the new ZIP file of the new version from GitHub.
2. In Blender Preferences, install the new ZIP file just like the first time. It will replace the older version.
3. Restart Blender to ensure all scripts load correctly.

### Uninstallation:
1. Go to **Edit > Preferences > Add-ons**.
2. Find the **AutoTrack** add-on, expand its details, and select **Uninstall**.

---

## 4. COLMAP: Where to Get It and How to Configure It

COLMAP is a separate, free program. The add-on runs it in the background automatically; you do not need to know how to use it.

* **Where to get it:** Download the official version from [https://colmap.github.io/install.html](https://colmap.github.io/install.html) and install it on your system.
* **Where to specify in add-on settings:** In the add-on preferences in Blender (**Edit > Preferences > Add-ons > AutoTrack Point Cloud**), find the **COLMAP** field. Point to the COLMAP folder, the `COLMAP.bat` file (Windows), or the `colmap` program (Linux) in it.
* **Folder roboczy** ("Working folder"): in the same place, you can choose the drive where the add-on saves frames during calculations. This is useful when there is little space on the main drive.
* **What happens without it:** If you do not specify COLMAP, the add-on will automatically switch to Blender's built-in tracker, though results may be less accurate in difficult lighting conditions.

---

## 5. Depth Model (Artificial Intelligence)

An AI-based depth model is required for wall detection and building a 3D mesh.

1. **Internet permission:** Blender must have network access enabled. Go to **Edit > Preferences > System** and make sure **Allow Online Access** is checked.
2. **Installing the model:** In the side panel of the add-on in the movie clip editor, you will find the **Zainstaluj model głębi** ("Install depth model") button. Next to it, you can see how much data will be downloaded. Just click once.

---

## 6. How to Record a Good Video

The precision of camera tracking and wall detection depends on recording quality. Here is a summary of rules:

| Recording Features | Yes (Recommended) | No (Avoid) |
| :--- | :--- | :--- |
| **Camera motion** | Walk slowly sideways (to get parallax) | Rotate in place without moving |
| **Lighting** | Bright, stable room lighting | Dark corners, strong reflections, flickering light |
| **Stability** | Steady walk without sudden jerks | Fast, violent phone shaking |
| **Environment** | Visible floor and walls with features: furniture, paintings, doors | Plain, smooth white walls without any details |
| **Length** | 15-20 seconds to start | Several minutes: calculation takes a very long time |
| **Zoom** | Single lens throughout the whole video | Zooming in while recording |

---

## 7. First Use Step by Step

1. Change one of Blender's windows to the **Movie Clip Editor** and click **Open** to specify the video.
2. Press the **N** key to open the side panel, and go to the **AutoTrack** tab.
3. Click the main, most important button: **Zrób wszystko: kamera i ściany** ("Do everything: camera and walls").
4. **What you see during the process:** On the screen, you will see a progress bar and information about the current calculation stage (e.g., camera tracking, building depth mesh). A short video takes a few minutes to compute, and a long one up to half an hour.
5. **Interrupting work:** At any time, you can press the **Esc** key to safely abort calculations.

---

## 8. What Was Created in the Scene and What's Next

In the scene, you will find a camera that moves like your phone, as well as:
* **Podloga** ("Floor"), **Sufit** ("Ceiling"), **Sciana_1** ("Wall_1"), **Sciana_2** ("Wall_2"), etc., in the **Sciany** ("Walls") collection. Only what the add-on recognized in the video is created.
* **Szafa_lub_drzwi** ("Wardrobe_or_door"): a narrow plane standing in front of the wall.
* **AutoTrack Points**: point cloud, helpful for placing objects.
* **AutoTrack Depth Mesh**: depth mesh from which the add-on reads walls. It is uneven, and that is normal, so it is hidden once walls are detected. You can show it with the **Pokaż siatkę** ("Show mesh") option in the **Zaawansowane** ("Advanced") > **Siatka głębi** ("Depth mesh") section.
* **AutoTrack Root**: empty parent object that can be used to scale the entire scene up or down.

### How to check if it succeeded:
1. View the result in the panel: **Błąd dopasowania** ("Tracking error") below 0.5 pixels is good.
2. In the 3D window, open **Zaawansowane** ("Advanced") > **Wstawianie, render i eksport** ("Insertion, render and export") and click **Dodaj stożki testowe** ("Add test cones").
3. Turn on camera view (key **Numpad 0**) and play the video (**Spacebar**). Cones should stay in place rather than floating across the image.

### How to add your own object to stand on the floor:
1. In the 3D window, select the **Podloga** ("Floor") object, choose **Shift+S > Cursor to Selected**. The cursor will jump to the floor.
2. Add an object (**Shift+A**). It will appear in that spot.
3. Move it with the **G** key, then **Shift+Z**, so it only moves along the floor and doesn't change height. If the object's origin is not at its bottom, lift it (**G**, then **Z**).

### How to combine it with video:
In the **Zaawansowane** ("Advanced") > **Wstawianie, render i eksport** ("Insertion, render and export") section, click **Render na tle wideo** ("Render on video background"). The add-on will prepare the scene so your object is visible over the footage. Set the render engine to **Cycles**: then the walls and the floor only catch object shadows and do not obscure the video. Then render the video as usual (**Render > Render Animation**).

---

## 9. Settings Worth Knowing

In the add-on side panel, you will find several useful configuration options:

| Setting Name | What It Does |
| :--- | :--- |
| **Silnik** ("Engine") | Choice of tracking program for footage and camera calculation. |
| **Więcej cech** ("More features") | Finds about twice as many points and matches them geometrically (more stable handheld motion, longer calculation time). |
| **LightGlue** | More accurate feature matching using AI (much slower, NVIDIA cards only). |
| **Wygładź ruch** ("Smooth motion") | Removes camera shakes and jumps. |
| **Wysokość kamery** ("Camera height") | Defines typical camera height above the floor during scene scaling. |
| **Wyrównaj pokój** ("Straighten the room") | Sets walls straight and joins them at the corners. Turn it off for rooms with an unusual shape. |
| **Czułość** ("Sensitivity") | Slider regulating how eagerly walls are detected from the depth mesh (higher value finds more walls). |

---

## 10. Re-detecting Walls and Sensitivity

If the automatically detected walls do not match your expectations perfectly:
1. Open the **Ściany** ("Walls") section in the add-on panel.
2. Use the **Czułość** ("Sensitivity") slider — increase it if you want to detect more smaller or less visible walls, or decrease it to keep only the most important planes.
3. Click the **Wykryj ściany** ("Detect walls") button again. The new result will replace previous wall objects in the scene (unless you renamed them earlier in the Outliner).

---

## 11. Export

When your scene is ready, you can export data to other 3D software or game engines:
1. In the **Zaawansowane** ("Advanced") > **Wstawianie, render i eksport** ("Insertion, render and export") section, click the **Eksport do innych programów** ("Export to other programs") button.
2. In the dialog window, choose the target folder.
3. The camera will be saved in formats like FBX, Alembic, or USD, while the point cloud and depth mesh will be exported as PLY or OBJ files.

---

## 12. Most Common Issues

Here are the 6 most common problems and their quick solutions:

1. **Najpierw otwórz film** ("Open video first")  
   *Solution:* No video clip is selected in Blender's movie clip editor. Load the footage before running the add-on.
2. **Model głębi nie jest zainstalowany** ("Depth model is not installed")  
   *Solution:* Click the **Zainstaluj model głębi** ("Install depth model") button in the add-on panel.
3. **Najpierw zbuduj siatkę głębi** ("Build depth mesh first")  
   *Solution:* Walls are created from the depth mesh, which does not exist yet. Click **Zrób wszystko: kamera i ściany** ("Do everything: camera and walls") or **Zbuduj siatkę głębi** ("Build depth mesh").
4. **Dostęp online jest wyłączony** ("Online access is disabled")  
   *Solution:* Enable the **Allow Online Access** option in **Edit > Preferences > System**.
5. **Błąd dopasowania kamery / za mało punktów** ("Camera tracking error / too few points")  
   *Solution:* Record the video again, walking smoothly sideways and ensuring good lighting and a visible floor.
6. **Siatka głębi jest w trybie edycji** ("Depth mesh is in edit mode")  
   *Solution:* Switch the object from edit mode to object mode in Blender (using the `Tab` key), and then repeat the operation.

You can find the full, detailed list of messages, warnings, and advanced tips in the [problemy.md](problemy.md) (in Polish) file.
