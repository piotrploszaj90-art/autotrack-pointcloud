# Troubleshooting Guide

The add-on shows its messages in Polish. Find yours below; the English meaning is next to it.

1. **Najpierw otwórz film** ("Open video first")  
   This means no video clip is selected in Blender's movie clip editor. Load your video footage before running the add-on.

2. **Model głębi nie jest zainstalowany** ("Depth model is not installed")  
   This means the system is missing the downloaded AI depth estimation model. Click the **Zainstaluj model głębi** (Install depth model) button in the add-on panel.

3. **Najpierw zbuduj siatkę głębi** ("Build depth mesh first")  
   This means you are trying to detect walls before a depth mesh has been created. Use the **Zrób wszystko** (Do everything) button or go to the **Zaawansowane > Siatka głębi** (Advanced > Depth mesh) section and click **Zbuduj siatkę głębi** (Build depth mesh).

4. **Najpierw dopasuj kamerę (Śledź i dopasuj)** ("Track camera first (Track & Match)")  
   This means the camera path has not been calculated yet. Run the tracking and camera matching process before building depth.

5. **Klip nie ma czytelnych klatek** ("Clip has no readable frames")  
   This means the selected video file does not allow the processing engine to read frames. Check if the video file path is correct and the file is not corrupted.

6. **Nie znaleziono wystarczającej liczby punktów do śledzenia w materiale** ("Not enough tracking points found in the footage")  
   This means there are too few clear details or lighting is too weak in the video. Record a video in a brighter environment with more visible textures and reference points.

7. **Błąd dopasowania kamery** ("Camera matching error")  
   This means the algorithm could not correctly determine camera motion from the points. Try recording a video by walking smoothly sideways (not just rotating your phone in place) to get proper parallax.

8. **Pozostało tylko X użytecznych ścieżek, potrzeba co najmniej Y** ("Only X useful tracks left, at least Y needed")  
   This means too many points with large errors were discarded during data cleanup. Record a more stable video in better lighting.

9. **Dostęp online jest wyłączony: włącz go w Preferencje > System > Sieć** ("Online access is disabled: enable it in Preferences > System > Network")  
   This means Blender is blocking downloading the depth model from the internet. Go to **Edit > Preferences > System** and check the **Allow Online Access** option.

10. **Siatka głębi wyszła pusta** ("Depth mesh came out empty")  
    This means the depth estimation process did not return any geometric data. Try building the depth mesh again, and if that doesn't help, use a brighter and longer video.

11. **Siatka głębi jest w trybie edycji: najpierw przełącz ją w tryb obiektu** ("Depth mesh is in edit mode: switch to object mode first")  
    This means the depth mesh object is currently being edited at the mesh level. Return to object mode in Blender (using the `Tab` key), then repeat the operation.

12. **Nie znaleziono podłogi, sufitu ani ścian w siatce głębi** ("No floor, ceiling or walls found in depth mesh")  
    This means the algorithm failed to extract room planes from the finished depth mesh. Increase the sensitivity (the **Czułość** (Sensitivity) slider in the **Ściany** (Walls) section) to find more walls.

## Not an error, just information

1. **Błąd ... px: dalsze odrzucanie punktów osłabiłoby wynik** ("Error ... px: further dropping points would weaken the result")  
   This means the algorithm stopped dropping inaccurate points because removing them further would worsen camera matching quality. It is worth checking these spots in the video, as they may contain fast movements or motion blur.

2. **Słabsze klatki: ...** ("Weaker frames: ...")  
   This means some frames had less stable points or poorer matching during the tracking process. It is worth checking these spots in the video to see if there was a camera jolt or light reflection.

3. **uzupełniono rozmyte klatki: ...** ("filled in blurred frames: ...")  
   This means fast camera movement blurred some frames, but the system successfully filled in them with neighboring images. It is worth checking these spots in the video to make sure the transition looks natural.

4. **uzupełniono niepewne klatki: ...** ("filled in uncertain frames: ...")  
   This means a few frames had few points, and the calculated camera jumped off the path of neighboring frames, and image matches did not show it was right. The program skipped these cameras and routed motion between neighbors. It is worth checking these spots in the video, as the image and points may drift slightly there. The matching error does not include filled in frames; error with them is in the log.

5. **Nie znaleziono podłogi: zorientowano wg kamery, skala przybliżona** ("No floor found: oriented by camera, approximate scale")  
   The program set the scene upright according to the camera, but did not find the floor, so it does not know its true scale. It assumed a nominal distance from the camera to the points (3 meters), so walls and objects may have incorrect sizes. You can fix this in one of two ways: record a video showing the floor—then the scale will set automatically from typical camera height—or change the scale manually. Select the **AutoTrack Root** empty object in the Outliner or 3D view (this is the parent object of the entire tracked scene) and press `S` to change its scale, fitting the size to a known object. The scale of this object enlarges or shrinks the camera, point cloud, and depth mesh together. Finished walls do not change with it, so click **Wykryj ściany** (Detect walls) again afterwards.
