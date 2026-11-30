# Benchmark questions (182 main + 16 timing)

System answers from `baselines/cctv_memory_original/predictions.jsonl`: 142 of 198 right (all splits). ✔ right, ✘ wrong.

Times are minutes:seconds from the start of the video (or of its labelled segment).

## MEVA (55 questions, 11 videos)

### meva/2018-03-07.16-50-00.16-55-00.bus.G331  ·  test  ·  1920x1080, indoor, elevated, 300 s, starts 16:50:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 011 | Is there a moment when someone picks up an object? | yes | yes | ✔ |
| 014 | Did anyone pick up an object after 16:52? | yes | yes | ✔ |
| 019 | Is there a moment when someone puts an object down? | yes | yes | ✔ |
| 022 | Did anyone put an object down after 16:52? | yes | yes | ✔ |
| 033 | Did anyone leave a package behind at any point? | no | yes | ✘ |
| 035 | Did anyone ride a bicycle at any point? | no | no | ✔ |
| 012 | When did someone first pick up an object? | 0:25.1–0:26.0 | 0:24.0 | ✔ |

### meva/2018-03-07.16-50-00.16-55-00.bus.G340  ·  test  ·  1920x1080, outdoor, elevated, 300 s, starts 16:50:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 012 | Did any vehicle stop at any point? | yes | yes | ✔ |
| 014 | How many times did a vehicle stop? | 6 (±1) | 2 | ✘ |
| 015 | Did any vehicle stop after 16:53? | yes | yes | ✔ |
| 024 | Did any vehicle start moving? | yes | yes | ✔ |
| 027 | Did any vehicle start moving after 16:51? | yes | yes | ✔ |
| 030 | Did any vehicle make a U-turn at any point? | no | no | ✔ |
| 013 | At what time did a vehicle stop for the first time? | 0:20.4–0:22.9 | 0:20.6 | ✔ |
| 025 | When did a vehicle first start moving? | 0:04.6–0:09.5 | 0:08.2 | ✔ |

### meva/2018-03-07.17-00-00.17-05-00.bus.G506  ·  test  ·  1920x1072, outdoor, elevated, 300 s, starts 17:00:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 028 | Did anyone leave a package behind? | no | no | ✔ |

### meva/2018-03-07.17-30-05.17-35-05.hospital.G341  ·  dev  ·  1920x1080, outdoor, elevated, 300 s, starts 17:30:05

| # | Question | Answer | System | |
|---|---|---|---|---|
| 024 | Did any vehicle stop at any point? | no | no | ✔ |
| 025 | Did anyone pick up an object at any point? | no | no | ✔ |
| 032 | Did anyone leave a package behind? | no | no | ✔ |
| 033 | Did anyone put an object down? | no | yes | ✘ |

### meva/2018-03-09.10-40-00.10-45-00.school.G419  ·  dev  ·  1920x1072, indoor, elevated, 300 s, starts 10:40:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 017 | Did anyone put an object down? | no | yes | ✘ |

### meva/2018-03-11.11-20-00.11-25-00.school.G330  ·  test  ·  1920x1080, indoor, elevated, 300 s, starts 11:20:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone pick up an object at any point? | yes | yes | ✔ |
| 003 | Did anyone put an object down? | yes | yes | ✔ |
| 023 | Did anyone leave a package behind? | no | no | ✔ |
| 031 | Did anyone ride a bicycle at any point? | no | no | ✔ |

### meva/2018-03-11.17-15-00.17-20-00.school.G299  ·  test  ·  1920x1080, indoor, elevated, 300 s, starts 17:15:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 009 | Is there a moment when someone picks up an object? | yes | yes | ✔ |
| 014 | Did anyone put an object down at any point? | yes | yes | ✔ |
| 016 | Did anyone put an object down after 17:17? | yes | no | ✘ |
| 023 | Did anyone leave a package behind at any point? | no | no | ✔ |
| 025 | Did anyone ride a bicycle? | no | no | ✔ |
| 010 | When did someone first pick up an object? | 0:06.7–0:07.2 | 0:43.3 | ✘ |

### meva/2018-03-12.10-10-01.10-15-01.school.G423  ·  test  ·  1920x1072, indoor, elevated, 300 s, starts 10:10:01

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone pick up an object at any point? | yes | yes | ✔ |
| 012 | Did anyone put an object down at any point? | yes | yes | ✔ |
| 014 | Did anyone put an object down after 10:13? | yes | yes | ✔ |
| 024 | Did anyone ride a bicycle? | no | no | ✔ |
| 026 | Did anyone leave a package behind? | no | yes | ✘ |

### meva/2018-03-15.14-55-00.15-00-00.school.G421  ·  test  ·  1920x1072, indoor, elevated, 300 s, starts 14:55:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone pick up an object at any point? | yes | yes | ✔ |
| 003 | Did anyone put an object down? | yes | yes | ✔ |
| 025 | Did any vehicle reverse? | no | no | ✔ |
| 029 | Did any vehicle turn left at any point? | no | no | ✔ |
| 030 | Did any vehicle make a U-turn? | no | no | ✔ |
| 002 | When did someone first pick up an object? | 0:06.0–0:06.5 or 0:07.3–0:08.3 | 0:19.4 | ✘ |

### meva/2018-03-15.15-15-00.15-20-00.bus.G331  ·  test  ·  1920x1080, indoor, elevated, 300 s, starts 15:15:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 011 | Is there a moment when someone picks up an object? | yes | yes | ✔ |
| 014 | Did anyone pick up an object after 15:17? | yes | yes | ✔ |
| 030 | Did anyone ride a bicycle at any point? | no | no | ✔ |
| 012 | When did someone first pick up an object? | 0:10.5–0:11.0 | 1:17.5 | ✘ |

### meva/2018-03-15.15-15-00.15-20-00.school.G424  ·  test  ·  1920x1080, outdoor, elevated, 300 s, starts 15:15:00

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Is there a moment when a vehicle starts moving? | yes | yes | ✔ |
| 004 | Is there a moment when a vehicle stops? | yes | yes | ✔ |
| 007 | Did any vehicle turn left? | yes | no | ✘ |
| 010 | Did any vehicle turn left after 15:16? | yes | no | ✘ |
| 015 | Is there a moment when a vehicle turns right? | yes | no | ✘ |
| 018 | Did any vehicle turn right after 15:18? | yes | no | ✘ |
| 031 | Did anyone leave a package behind at any point? | no | no | ✔ |
| 002 | At what time did a vehicle start moving for the first time? | 0:29.4–0:33.1 | 0:03.2 | ✘ |
| 016 | When did a vehicle first turn right? | 0:20.4–0:25.5 | none | ✘ |

## UrbanTracker (41 questions, 4 videos)

### urbantracker/atrium  ·  test  ·  800x600, indoor, high, 603 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any people appear? | yes | yes | ✔ |
| 002 | How many people appear in the video? | 50 (±5) | 47 | ✔ |
| 003 | Did any bicycle ride through the scene? | no | no | ✔ |
| 004 | Did any motorcycle drive through the scene? | no | no | ✔ |
| 005 | Did a bus drive through? | no | no | ✔ |
| 006 | Did a truck drive through? | no | no | ✔ |
| 007 | What was the largest number of people visible at the same time? | 4 (±1) | 4 | ✔ |

### urbantracker/rouen  ·  test  ·  1024x576, outdoor, elevated, 24 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any people appear? | yes | yes | ✔ |
| 002 | How many people were there in total? | 9 (±1) | 11 | ✘ |
| 003 | Did any cars drive through the scene? | yes | no | ✘ |
| 004 | How many cars drive through the scene? | 4 (±1) | 10 | ✘ |
| 005 | Did a cyclist ride through? | yes | no | ✘ |
| 006 | How many bicycles ride through? | 1 | 0 | ✘ |
| 008 | Did a motorcycle drive through? | no | no | ✔ |
| 009 | Did any bus drive through the scene? | no | no | ✔ |
| 010 | Did any truck drive through the scene? | no | no | ✔ |
| 011 | What was the largest number of people visible at the same time? | 5 (±1) | 5 | ✔ |
| 012 | What was the largest number of moving vehicles visible at the same time? | 2 | 4 | ✘ |
| 007 | When did the first cyclist ride through? | 0:14.4–0:16.4 | none | ✘ |

### urbantracker/sherbrooke  ·  test  ·  800x600, outdoor, high, 33 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any people appear? | yes | yes | ✔ |
| 002 | How many people appear in the video? | 4 (±1) | 6 | ✘ |
| 003 | Did a car drive through? | yes | yes | ✔ |
| 004 | How many cars drive through the scene? | 14 (±1) | 18 | ✘ |
| 005 | Did a bicycle ride through? | no | no | ✔ |
| 006 | Did any motorcycle drive through the scene? | no | no | ✔ |
| 007 | Did any bus drive through the scene? | no | yes | ✘ |
| 008 | Did any truck drive through the scene? | no | yes | ✘ |
| 009 | What was the largest number of people visible at the same time? | 3 (±1) | 4 | ✔ |
| 010 | What was the largest number of moving vehicles visible at the same time? | 5 (±1) | 13 | ✘ |

### urbantracker/stmarc  ·  dev  ·  1280x720, outdoor, elevated, 33 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any people appear? | yes | yes | ✔ |
| 002 | How many people were there in total? | 13 (±1) | 20 | ✘ |
| 003 | Did any cars drive through the scene? | yes | yes | ✔ |
| 004 | How many cars drive through the scene? | 7 (±1) | 10 | ✘ |
| 005 | Did a cyclist ride through? | yes | yes | ✔ |
| 006 | How many bicycles ride through? | 2 | 2 | ✔ |
| 008 | Did any motorcycle drive through the scene? | no | no | ✔ |
| 009 | Did a bus drive through? | no | no | ✔ |
| 010 | Did a truck drive through? | no | no | ✔ |
| 011 | What was the largest number of people visible at the same time? | 6 (±1) | 11 | ✘ |
| 012 | What was the largest number of moving vehicles visible at the same time? | 2 | 4 | ✘ |
| 007 | When did the first cyclist ride through? | 0:13.7–0:15.7 | 0:15.4 | ✔ |

## CAVIAR (11 questions, 4 videos)

### caviar/OneLeaveShop1cor  ·  test  ·  384x288, indoor, elevated, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | How many different people walked through? | 6 (±1) | 7 | ✔ |
| 005 | Did anyone stop in front of the shop window at any point? | yes | no | ✘ |
| 007 | Did anyone stand still for a while? | no | no | ✔ |
| 006 | When did someone first stop in front of the shop window? | 0:00.0–0:11.8 | none | ✘ |

### caviar/OneLeaveShop1front  ·  test  ·  384x288, indoor, frontal, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | How many people appear in the video? | 2 | 2 | ✔ |
| 005 | Did anyone stand still for a while? | no | no | ✔ |

### caviar/OneStopMoveEnter1cor  ·  test  ·  384x288, indoor, elevated, 64 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | How many people appear in the video? | 19 (±2) | 18 | ✔ |
| 008 | Did anyone stop in front of the shop window at any point? | yes | yes | ✔ |
| 010 | Is there a moment when someone stands still for a while? | yes | yes | ✔ |

### caviar/OneStopMoveEnter1front  ·  dev  ·  384x288, indoor, frontal, 64 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | How many people appear in the video? | 15 (±2) | 14 | ✔ |
| 005 | Is there a moment when someone stops in front of the shop window? | yes | yes | ✔ |

## PIROPO (4 questions, 1 videos)

### piropo/omni1B_test2  ·  test  ·  800x600, indoor, overhead_fisheye, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | What was the largest number of people visible at the same time? | 2 | 2 | ✔ |
| 002 | Was there ever a moment with nobody in view? | yes | no | ✘ |
| 003 | How many people were visible at 09:15:04? | 2 | 2 | ✔ |
| 004 | How many people were visible at 09:15:08? | 2 | 2 | ✔ |

## Mall (5 questions, 1 videos)

### mall/mall  ·  test  ·  640x480, indoor, elevated, 1000 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | What was the largest number of people visible at the same time? | 53 (±8) | 8 | ✘ |
| 002 | Was there ever a moment with nobody in view? | no | yes | ✘ |
| 003 | How many people were visible at 13:42:30? | 25 (±4) | 8 | ✘ |
| 004 | How many people were visible at 13:46:15? | 43 (±6) | 2 | ✘ |
| 005 | How many people were visible at 13:54:36? | 30 (±4) | 2 | ✘ |

## GMDCSA-24 (65 questions, 60 videos)

### gmdcsa24/s1-adl-02  ·  dev  ·  1280x720, indoor, eye_level, day, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s1-adl-03  ·  dev  ·  1280x720, indoor, eye_level, day, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s1-adl-07  ·  dev  ·  1280x720, indoor, eye_level, day, 8 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s1-adl-08  ·  dev  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s1-adl-11  ·  test  ·  1280x720, indoor, eye_level, day, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s1-adl-14  ·  dev  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s1-adl-16  ·  test  ·  1280x720, indoor, eye_level, day, 4 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s1-fall-01  ·  test  ·  1280x720, indoor, eye_level, day, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |
| 002 | When did the person fall? | 0:02.3–0:04.4 | 0:03.0 | ✔ |

### gmdcsa24/s1-fall-05  ·  test  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s1-fall-11  ·  test  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s1-fall-12  ·  test  ·  1280x720, indoor, eye_level, day, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s2-adl-02  ·  test  ·  1280x720, indoor, eye_level, day, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s2-adl-05  ·  test  ·  1280x720, indoor, eye_level, day, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s2-adl-12  ·  test  ·  1280x720, indoor, eye_level, day, 8 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s2-adl-14  ·  test  ·  1280x720, indoor, eye_level, night, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s2-adl-15  ·  test  ·  1280x720, indoor, eye_level, night, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s2-adl-16  ·  test  ·  1280x720, indoor, eye_level, night, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s2-adl-19  ·  test  ·  1280x720, indoor, eye_level, night, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s2-adl-23  ·  test  ·  640x480, indoor, eye_level, night, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s2-fall-04  ·  dev  ·  1280x720, indoor, eye_level, day, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s2-fall-05  ·  test  ·  1280x720, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s2-fall-08  ·  test  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s2-fall-09  ·  test  ·  1280x720, indoor, eye_level, day, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s2-fall-11  ·  test  ·  1280x720, indoor, eye_level, night, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |

### gmdcsa24/s2-fall-13  ·  test  ·  640x480, indoor, eye_level, night, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s2-fall-14  ·  dev  ·  640x480, indoor, eye_level, night, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |

### gmdcsa24/s2-fall-16  ·  test  ·  1280x720, indoor, eye_level, day, 4 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |
| 002 | When did the person fall? | 0:00.4–0:01.9 | 0:01.5 | ✔ |

### gmdcsa24/s2-fall-18  ·  test  ·  1280x720, indoor, eye_level, day, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s2-fall-19  ·  test  ·  1280x720, indoor, eye_level, day, 16 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s2-fall-20  ·  test  ·  1280x720, indoor, eye_level, day, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s2-fall-21  ·  test  ·  1280x720, indoor, eye_level, day, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

### gmdcsa24/s2-fall-23  ·  test  ·  1280x720, indoor, eye_level, day, 8 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |
| 002 | At what moment did the person fall? | 0:03.3–0:04.9 | 0:04.2 | ✔ |

### gmdcsa24/s2-fall-24  ·  test  ·  1280x720, indoor, eye_level, day, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s3-adl-01  ·  dev  ·  1280x720, indoor, eye_level, day, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s3-adl-03  ·  test  ·  1280x720, indoor, eye_level, day, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s3-adl-05  ·  test  ·  1280x720, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s3-adl-08  ·  dev  ·  1280x720, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s3-adl-09  ·  test  ·  1280x720, indoor, eye_level, day, 8 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s3-adl-13  ·  test  ·  1280x720, indoor, eye_level, night, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s3-adl-19  ·  test  ·  640x480, indoor, eye_level, night, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s3-adl-20  ·  dev  ·  640x480, indoor, eye_level, night, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s3-adl-21  ·  test  ·  1280x720, indoor, eye_level, day, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s3-fall-05  ·  test  ·  1280x720, indoor, eye_level, day, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s3-fall-07  ·  test  ·  1280x720, indoor, eye_level, day, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s3-fall-12  ·  test  ·  1280x720, indoor, eye_level, day, 4 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |
| 002 | At what moment did the person fall? | 0:01.6–0:04.3 | none | ✘ |

### gmdcsa24/s3-fall-13  ·  test  ·  1280x720, indoor, eye_level, day, 4 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |

### gmdcsa24/s3-fall-16  ·  test  ·  1280x720, indoor, eye_level, night, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |

### gmdcsa24/s3-fall-17  ·  test  ·  1280x720, indoor, eye_level, night, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s3-fall-19  ·  test  ·  640x480, indoor, eye_level, night, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | no | ✘ |

### gmdcsa24/s4-adl-01  ·  dev  ·  1280x720, indoor, eye_level, lights_off, 12 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s4-adl-03  ·  test  ·  1280x720, indoor, eye_level, lights_off, 9 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s4-adl-11  ·  dev  ·  1280x720, indoor, eye_level, lights_off, 11 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s4-adl-15  ·  dev  ·  1280x720, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s4-adl-19  ·  test  ·  640x480, indoor, eye_level, day, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | no | no | ✔ |

### gmdcsa24/s4-adl-20  ·  test  ·  640x480, indoor, eye_level, day, 18 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | no | no | ✔ |

### gmdcsa24/s4-fall-01  ·  test  ·  640x480, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |
| 002 | At what moment did the person fall? | 0:01.1–0:02.4 | none | ✘ |

### gmdcsa24/s4-fall-03  ·  test  ·  640x480, indoor, eye_level, lights_off, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s4-fall-05  ·  test  ·  1280x720, indoor, eye_level, lights_off, 7 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | no | ✘ |

### gmdcsa24/s4-fall-07  ·  dev  ·  1280x720, indoor, eye_level, lights_off, 6 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did the person fall? | yes | yes | ✔ |

### gmdcsa24/s4-fall-10  ·  dev  ·  1280x720, indoor, eye_level, day, 5 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did anyone fall down? | yes | yes | ✔ |

## Wikimedia Commons (17 questions, 9 videos)

### animals/black_bear_trail_camera  ·  test  ·  1920x1080, outdoor, ground_trail_camera, 64 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | bear / black bear | bear | ✔ |

### animals/canada_geese_trail_camera  ·  dev  ·  1280x720, outdoor, ground_trail_camera, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | bird / duck / geese / goose | goose | ✔ |

### animals/canada_lynx_trail_camera  ·  test  ·  1920x1080, outdoor, ground_trail_camera, 30 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | bobcat / cat / lynx / wildcat | lynx | ✔ |

### animals/cat_meowing_into_camera  ·  test  ·  430x360, outdoor, ground_trail_camera, 15 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Is there an animal in this video? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | cat / kitten | cat | ✔ |

### animals/fox_family_cam  ·  test  ·  720x576, outdoor, ground_trail_camera, 79 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | fox / foxes | fox | ✔ |

### animals/jaguarundi_camera_trap  ·  test  ·  848x480, outdoor, ground_trail_camera, 15 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Is there an animal in this video? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | cat / cougar / jaguarundi / wildcat | jaguarundi | ✔ |

### animals/small_mammals_camera_trap  ·  dev  ·  720x576, outdoor, ground_trail_camera, 19 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |

### animals/weasel_trail_camera  ·  test  ·  1280x720, outdoor, ground_trail_camera, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Is there an animal in this video? | yes | no | ✘ |
| 002 | What kind of animal appears in the video? | ermine / mink / stoat / weasel | None | ✘ |

### animals/wolf_trail_camera  ·  test  ·  1280x720, outdoor, ground_trail_camera, 10 s

| # | Question | Answer | System | |
|---|---|---|---|---|
| 001 | Did any animal appear? | yes | yes | ✔ |
| 002 | What kind of animal appears in the video? | canid / coyote / dog / wolf | wolf | ✔ |

