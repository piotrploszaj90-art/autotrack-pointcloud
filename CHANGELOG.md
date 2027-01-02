# Changelog

## 1.8.0 (not released yet)

1. **Steadier camera** — short jerks and zigzags are removed from the camera path, quick real motion stays, and sudden jumps of the scene scale are corrected.
2. **Doors standing ajar** — a door opened by 30-45 degrees no longer makes the whole wall disappear.
3. **Windows** — a window is cut out of the wall instead of removing the whole wall.
4. **Narrow pieces of wall** — wall pieces about 40-60 cm wide between a door and a window, or between two windows, now usually stay.
5. **L-shaped rooms** — walls face the room they were filmed from, and the wall at an inner corner is no longer named a wardrobe.
6. **More walls found** — walls with few points are found when they are wide, evenly covered and aligned with the room. Narrow passages stay open and the floor is kept.
7. **Easier panel** — one next step with one big button, and the result rated in plain words. When it could be better, there is one piece of advice. The numbers are under **Details**.
8. **Full disk** — free space is checked before a model is downloaded, and an interrupted export leaves only whole files.
9. **Upright dark rooms** — when the depth mesh is too warped to show which way is up, the scene is stood upright by the way the camera was held.
10. **Clearer messages** — error messages say what to do next, and with Blender set to Polish every message is in Polish.
11. **Walls in the export** — the detected floor, ceiling and walls are also written to `<name>_walls.fbx`, each as a separate object.
12. **Floor, not table top** — a table or bed with more points than the floor under it is no longer taken for the floor, so the scale and the height of the scene come out right.
13. **Export into a folder without write access** — one message asks for another folder before anything is exported, instead of a "disk may be full" error for every file.
14. **Model install messages** — a folder without write access or a full disk is now named as the cause, instead of the advice to check the internet connection.
15. **Stopping a solve** — stopping with Esc at the wrong moment no longer makes **Densify** refuse with "A tripod shot has no depth".
16. **Polish messages** — the last English fragments in solve messages are now translated in a Polish Blender.
17. **Cancelling** — after a cancel or a time limit the add-on also closes the programs that COLMAP or the depth model started, so nothing keeps running in the background.
18. **Missing images** — when the footage is an image sequence and its images were deleted or moved, a message names the missing file before the solve starts.
19. **Right reason for an error** — when the camera cannot be reconstructed, the message no longer shows a problem from an earlier step that was already solved.
20. **Several scenes in one file** — test cones, tracked points and the tracked plane made in one scene no longer disappear when the same tool is used in another scene, and a result you renamed is kept.
21. **Clear download messages** — when a depth model or the depth runtime cannot be downloaded, the message tells a missing file, a busy server and a broken internet connection apart and says what to do.
22. **Scene range outside the footage** — with **Scene Range** on, when the frame range of the scene misses the footage, the message names both ranges and says what to change, instead of only asking for more frames.
23. **Export with only a camera** — exporting a scene that holds nothing but the solved camera no longer ends with a Python error after the files are written.
24. **Clear message about the Work Folder**: when the Work Folder in the preferences is a file, cannot be created or does not allow writing, the message names that folder and says where to change it.
25. **Depth mesh no longer lost to a failed scale correction**: when the correction of a camera scale jump has to reject all the points that connect both parts of the shot, the camera stays as it was and the mesh and the walls are still built.
26. **Render Over Footage says when the video is missing**: when the video file was moved or deleted, the button stops with a message naming the file and leaves the scene unchanged. Before, it reported success.
27. **No second set of walls in an appended or copied scene**: when a scene with walls is appended to a file that already has walls, or copied with Full Copy, Detect Walls updates its walls instead of adding a second set. Walls you duplicated or renamed yourself are still left alone.
28. **Built-in tracker: a camera on only part of the film is no longer called good.** When the built-in tracker finds the
    camera for only some of the frames, the panel now says on how many, and the rating takes the missing frames into account.
29. Add Test Cones replaces only its own cones. Your objects in the "AutoTrack Test Cones"
    collection used to be deleted, and a light there stopped the button with an error.
30. Repeated frames are also found in re-encoded films, where compression leaves them slightly different
    (for example 25 fps saved as 30). They used to be treated as new views.
31. Exported files keep names written in any alphabet, and two films with long, similar names get separate
    files. The second export to the same folder used to replace the first without a warning.
32. The inner walls of a U-shaped room are named walls. They used to be taken for a wardrobe or a door, because
    another wall stood a few metres behind them.
33. No false beam under the ceiling in a passage that reaches the ceiling.
34. With a second video selected, the panel no longer shows "Done" and the camera rating of the first one. It offers the big button for the new video, and choosing the first video again brings its result back.
35. Rendering over the footage works in several scenes of one file. Setting it up in one scene used to put its video into the compositing of the other.
36. Your own compositing stays in the file when rendering over the footage is set up, and a changed colour of the test cones is kept.
37. Walls and the depth mesh from an earlier solve are no longer shown as done for a new camera: the panel offers to build them again.
38. Stopping the work, or an error before there is a new camera, brings back the previous resolution, frame rate and frame range of the scene.
39. Export leaves out walls and a depth mesh made for a previous camera, and says so, instead of writing them next to a camera they do not fit.
40. When a file is missing in the middle of an image sequence, the add-on names it in a warning. Blender ends the footage at the gap, and until now nothing said so.
41. **Render Over Footage at any render size** — the footage now fills the render also at 50 % or 200 % size and in a different shape. Before, it was cut off and did not match the model. After changing the shape of the render, click the button again.
42. The preview (proxy) size chosen in the Movie Clip Editor no longer affects the Blender engine: it always works on full frames, and your preview choice comes back afterwards. Before, a reduced preview changed the result, and with no proxy files the solve stopped with "Could not find enough trackable features".

## 1.7.2

1. **Solving without COLMAP works again** — with Blender's built-in tracker, versions 1.7.0 and 1.7.1 stopped with an error right after the solve, so no camera and no point cloud appeared. If you do not use COLMAP, please update.

## 1.7.1

1. **False walls removed** — false walls standing in front of the camera are removed.
2. **Door and passage openings** — walls have openings where the camera sees through a door or passage (a wall then consists of several parts).
3. **Tilted walls detected** — walls tilted on footage by up to 15 degrees are found.
4. **Stable depth mesh** — the depth mesh no longer bends heavily on dark videos.

## 1.7.0

1. **English interface** — the add-on is now in English. When Blender itself is set to Polish, the add-on is in Polish.
2. **English object names** — new walls are called **Floor**, **Ceiling**, **Wall_1** and **Wardrobe_or_Door**, in the **Walls** collection. Scenes made earlier keep their names and still work.
3. Everything listed under 1.6.1, which was not released as a separate package.

## 1.6.1

1. **Walls move with the scene** — e.g. after clicking **Orient Scene**.
2. **Material and settings protection** — re-detection preserves your material and wall settings as long as the wall is in a similar position.
3. **Automatic Cycles** — the **Render Over Footage** button automatically enables Cycles, so walls don't obscure the video.
4. **Fitted floor** — the floor no longer extends far outside the room.
5. **Switch in the Walls section** — the **Show Depth Mesh** switch is now also available in the **Walls** section.

## 1.6.0

1. **Straight room** — walls are set precisely straight, pieces of the same wall are joined, adjacent walls meet at the corners, and they stand on the floor. The **Straighten Room** switch in the **Walls** section allows you to turn this off.
2. **Single color** — walls, floor, and ceiling share a common light material **AutoTrack Walls**. Change it once, and it updates everywhere.
3. **No wavy mesh** — after wall detection, the colored depth mesh disappears from view. It returns when you enable the **Show Depth Mesh** option (Advanced > Depth Mesh).
4. **Walls do not obscure the video** — in Cycles render over footage, they only catch shadows from added objects.

Note: the height of walls without a visible ceiling is approximate, and the wall extends from the floor upwards even where the video showed only part of it.

## 1.5.0

1. **Do Everything: Camera and Walls button** — one click starts camera tracking, depth mesh building, and wall detection.
2. **Automatic wall detection** — the add-on can recognize the floor, ceiling, and room walls in the depth mesh, as well as straighten the scene to the floor, search for the floor, and tilted walls.
3. **Wall objects in Blender** — detected surfaces go to the dedicated `Walls` collection as ready mesh objects (`Floor`, `Ceiling`, `Wall_1`, etc.).
4. **Protection against overwriting** — re-detecting walls replaces old objects unless you rename them.
5. **Polish interface** — buttons, setting descriptions, messages and the export window were in Polish (English returned in 1.7.0).
6. **Wall sensitivity slider** — lets you easily control how precisely and how many walls should be detected.
7. **Small camera movement warning** — the add-on warns when the camera has moved too little to correctly determine point positions.
8. **Graphics card safety and CPU depth** — the add-on automatically detects situations when the graphics card fails silently or returns too few points, as well as when it is busy, and safely switches calculations to the CPU if needed.
9. **Camera path smoothing and frame skipping** — the add-on offers a **Smooth Motion** switch, skipping duplicate frames, and discarding weak points to reduce error (target below 0.35 pixels; when the target is unreachable, the add-on notes that further discarding would weaken the result). Discarding the weakest points runs in the background and can take up to a few minutes, while the panel constantly shows progress. Frames with few points are spared: the add-on does not strip all points from them.
10. **Lens correction** — short videos from known phones produce a less flattened scene.
11. **Ceiling even without visible floor** — the ceiling is also found when the floor is not visible in the video; its height is then calculated from the bottom edge of the point cloud.
12. **Wardrobe or door with a separate name** — a narrow vertical plane standing in front of a larger wall and parallel to it gets the name **Wardrobe_or_Door** so it is not mistaken for a wall.
13. **Automatic camera solving method change** — when solving the camera with the first method takes too long, the add-on interrupts it after a set time limit and automatically switches to the second method; nothing needs to be clicked.
14. **Troubleshooting guide** — a separate `docs/problems.md` file explains the messages and suggests what to do.
15. **Faster calculation** — video frames are saved by multiple processes at once, and results between steps are read directly without text conversion.
16. **Smoother camera on dark videos** — a few frames without points no longer block error reduction or smoothing of the entire camera.
17. **Approximate scale without floor** — when the floor is not visible in the video, the scene gets a reasonable size instead of a random one.
18. **Fast cancellation** — the Esc key interrupts calculation immediately, and you can start again afterwards.
19. **Disk cleanup** — the add-on automatically deletes its abandoned temporary files older than 2 days; files you asked to keep are left untouched.

### Known limits
- On difficult videos, the error may remain above 0.35 pixels.
- In the darkest parts of the video, some frames may be left without a camera or the camera may jitter slightly there.
- Very short or dark videos where the camera barely moves do not produce a good scene.
- In frames where the image itself jerked (e.g. due to phone stabilization), the camera will also jerk because it has to match the video.
- Some vertical planes might be a wardrobe or a door rather than a wall.
