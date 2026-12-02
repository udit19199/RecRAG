Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=e0998fb0a3a2f8a2 ===
Gold sentences and facts:
Sentence 0:  His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".
  Fact 0.0: The unnamed subject's American superior was General Dwight D. Eisenhower.
  Fact 0.1: Dwight D. Eisenhower wrote that the unnamed subject was 'blunt, at times to the point of rudeness'.
Sentence 1: Dwight David "Ike" Eisenhower ( ; October 14, 1890 – March 28, 1969) was an American politician and Army general who served as the 34th President of the United States from 1953 until 1961.
  Fact 1.0: Dwight David 'Ike' Eisenhower was born on October 14, 1890.
  Fact 1.1: Dwight David 'Ike' Eisenhower died on March 28, 1969.
  Fact 1.2: Dwight David 'Ike' Eisenhower was an American politician.
  Fact 1.3: Dwight David 'Ike' Eisenhower was an Army general.
  Fact 1.4: Dwight David 'Ike' Eisenhower served as the 34th President of the United States.
  Fact 1.5: Dwight David 'Ike' Eisenhower served as President from 1953 until 1961.

Retrieved items:
<item 1>
George H. W. Bush
George Herbert Walker Bush (born June 12, 1924) is an American politician who was the 41st President of the United States from 1989 to 1993 and the 43rd Vice
President of the United States from 1981 to 1989.

 A member of the Republican Party, he was previously a congressman, ambassador, and Director of Central Intelligence.

 He is the oldest living former President and Vice President.

 Previously known as simply "George Bush", since 2001, Bush has often been referred to as "George H. W. Bush", "Bush 41", "Bush the Elder", or "George Bush
Senior" to distinguish him from his eldest son, George W. Bush, the 43rd President of the United States.
</item 1>

<item 2>
Steven K. Galson
Steven Kenneth Galson (born 1956) is an American public health physician.

 He is currently Senior Vice President for Global Regulatory Affairs at Amgen, the S. California-based innovative global biopharmaceutical company.

 He is also Professor-at-Large at the Keck Graduate Institute for Applied Life Sciences in Clarmont, California.

 He is a retired rear admiral in the United States Public Health Service Commissioned Corps and public health administrator who served as the acting Surgeon
General of the United States from October 1, 2007 – October 1, 2009.

 He served concurrently as acting Assistant Secretary for Health from January 22, 2009 to June 25, 2009, and as the Deputy Director and Director of the Center
for Drug Evaluation and Research (CDER) at the Food and Drug Administration from 2001 to 2007.

 As the Acting Surgeon General, he was the commander of the United States Public Health Service Commissioned Corps and, while serving as the Assistant Secretary
for Health, was the operational head of the Public Health Service.
</item 2>

<item 3>
Presidency of Ronald Reagan
The presidency of Ronald Reagan began on January 20, 1981, when Ronald Reagan was inaugurated as President of the United States, and ended on January 20, 1989.

 Reagan, a Republican, took office as the 40th United States president following a landslide win over Democratic incumbent President Jimmy Carter in the 1980
presidential election.

 Reagan was succeeded by his vice president, George H. W. Bush, who won the 1988 presidential election with Reagan's support.
</item 3>

<item 4>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 4>

<item 5>
Dwight D. Eisenhower
Dwight David "Ike" Eisenhower ( ; October 14, 1890 – March 28, 1969) was an American politician and Army general who served as the 34th President of the United
States from 1953 until 1961.

 During World War II, he was a five-star general in the United States Army and served as Supreme Commander of the Allied Expeditionary Forces in Europe.

 He was responsible for planning and supervising the invasion of North Africa in Operation Torch in 1942–43 and the successful invasion of France and Germany in
1944–45 from the Western Front.
</item 5>

<item 6>
Gerald Ford
Gerald Rudolph Ford Jr. (born Leslie Lynch King Jr.; July 14, 1913 – December 26, 2006) was an American politician who served as the 38th President of the
United States from August 1974 to January 1977, following the resignation of Richard Nixon.

 Prior to this he served eight months as the 40th Vice President of the United States, following the resignation of Spiro Agnew.

 He was the first person appointed to the vice presidency under the terms of the 25th Amendment, and consequently the only person to have served as both Vice
President and President of the United States without being elected to executive office.

 Before his appointment to the vice presidency, Ford served 25 years as U.S. Representative from Michigan's 5th congressional district, the final nine of them
as the House Minority Leader.
</item 6>

<item 7>
Andrew Davis Bruce
Lieutenant General Andrew Davis Bruce (September 14, 1894 – July 28, 1969) was an American academic and soldier who served as the third president of the
University of Houston.

 He retired from the United States Army in 1954 as a lieutenant general after seeing action in both World War I and World War II and founding Fort Hood, Texas.

 Three countries, France, the Philippines, and the United States, awarded him service medals, including the Distinguished Service Cross, the U.S. Army's second
highest military decoration.

 Bruce is interred in Arlington National Cemetery.
</item 7>

<item 8>
James A. Winnefeld Jr.
James Alexander "Sandy" Winnefeld Jr. (born April 24, 1956) is a retired(On Special Mission in Afghanistan).

 United States Navy admiral who served as the ninth Vice Chairman of the Joint Chiefs of Staff from August 4, 2011 to July 31, 2015.

 He previously served as the fourth Commander, U.S. Northern Command (USNORTHCOM) and the 21st Commander, North American Aerospace Defense Command (NORAD) from
May 19, 2010 to August 3, 2011.

 Prior to that, Winnefeld served as Director for Strategic Plans and Policy, The Joint Staff which he concurrently served as the Senior Member, U.S. Delegation
to the U.N. Military Staff Committee.

 His other operational commands include serving as the Commander, U.S. Sixth Fleet and Commander, Allied Joint Command Lisbon.

 As the Vice Chairman of the Joint Chiefs of Staff, Winnefeld was the second highest-ranking officer in the United States Armed Forces, second only to the
Chairman of the Joint Chiefs of Staff.

 In 2015, he retired from the Navy after over 37 years of service.
</item 8>

<item 9>
List of current United States first spouses
In the United States, the first spouse (first lady for women, first gentleman for men) is the term used to refer to the spouse of a chief executive - that is,
of the spouse of the President of the United States (the First Lady of the United States and the First Gentleman of the United States) and the spouses of the
governors of the 50 U.S. states and U.S. territories (Guam, Northern Mariana Islands, Puerto Rico, American Samoa, and the United States Virgin Islands) and the
spouse of the mayor of the District of Columbia.

 (The spouses of many mayors are often called the "first lady" or "first gentleman" of the city as well, and the use of the terms sometimes extends even to the
spouses of college presidents).
</item 9>

<item 10>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 10>

<item 11>
Charles Pede
Lieutenant General Charles N. Pede is a military lawyer who currently serves as the 40th Judge Advocate General of the United States Army.

 General Pede was promoted from the rank of Brigadier General to the rank of Lieutenant General, bypassing the rank of Major General on July 26, 2017.
</item 11>

<item 12>
John Biddle (United States Army general)
John Biddle (February 2, 1859 – January 18, 1936) was career United States Army officer who became superintendent of the United States Military Academy.
</item 12>

<item 13>
Matthew Ridgway
General Matthew Bunker Ridgway (March 3, 1895 – July 26, 1993) was the 19 Chief of Staff of the United States Army.

 He served with great distinction during World War II, where he was the Commanding General (CG) of the 82nd Airborne Division, leading it in action in Sicily,
Italy and Normandy, before taking command of the newly formed XVIII Airborne Corps in August 1944, holding this post until the end of the war, commanding it in
the Battle of the Bulge, Operation Varsity and the Western Allied invasion of Germany.
</item 13>

<item 14>
William Flynn Martin
William Flynn Martin (born October 4, 1950) is an American energy economist, educator and international diplomat.

 Martin served as Special Assistant to President Reagan for National Security Affairs, Executive Secretary of the National Security Council in the West Wing of
the White House and Deputy Secretary of the Department of Energy during the Ronald Reagan administration.

 He was President of the Council of the University for Peace, appointed to the Council by Secretary General of the United Nations Kofi Annan and served as the
Executive Director of the Republican Platform Committee during the re-election bid of George H.W. Bush.

 He has held senior appointments and advisory positions under several Presidents including: Ronald Reagan, George H.W. Bush and George W. Bush.
</item 14>

<item 15>
Joseph R. Anderson
Joseph Reid Anderson (February 16, 1813 – September 7, 1892) was an American civil engineer, industrialist, and soldier.

 During the American Civil War he served as a Confederate general, and his Tredegar Iron Company was a major source of munitions and ordnance for the
Confederate States Army.

 Starting with a small forge and rolling mill in the mid-1830s, It was a flourishing operation by 1843 when he leased it.

 He eventually bought the company outright in 1848 and forcefully and aggressively built Tredegar Iron Works into the South's largest and most significant iron
works.

 When the Civil War broke out he entered the Army as a Brigadier General in 1861.

 Shortly after he was wounded and then resigned from the Army returning to the iron works.

 It was the Confederacy's major (and for much of the war only) source of cannons and munitions, employing some 900 workers, most of whom slaves.

 His plant was confiscated by the United States In 1865, but returned to him in 1867 and he remained president until his death.

 Anderson was very active in local civic and political affairs.
</item 15>

<item 16>
Robert Suettinger
Robert Suettinger was United States President Bill Clinton's national intelligence officer for East Asia at the National Intelligence Council (NIC) from
1997-1998.

 While there, Suettinger oversaw the preparation of national intelligence estimates for the director of the Central Intelligence Agency.

 His areas of specialty included the People's Republic of China and the North Korean nuclear weapons program.

 After working in the Clinton administration, Suettinger has been a senior analyst for the Brookings Institution where he wrote the book "Beyond Tiananmen – The
Politics of U.S.-China Relations, 1989-2000".

 He also is a senior advisor at The Stimson Center.
</item 16>

<item 17>
Bill Clinton
William Jefferson Clinton (born William Jefferson Blythe III; August 19, 1946) is an American politician who served as the 42nd President of the United States
from 1993 to 2001.

 Prior to the presidency, he was the Governor of Arkansas during two separate terms, from 1979 to 1981, and again from 1983 to 1992.

 Before that, he served as Arkansas attorney general, from 1977 to 1979.

 A member of the Democratic Party, Clinton was ideologically a New Democrat and many of his policies reflected a centrist "Third Way" political philosophy.
</item 17>

<item 18>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 18>

<item 19>
Richard E. Cavazos
Richard Edward Cavazos (born January 31, 1929), a Korean War recipient of the Distinguished Service Cross as a first lieutenant, who advanced in rank to become
the United States Army's first Hispanic four-star general.

 During the Vietnam War, as a lieutenant colonel, Cavazos was awarded a second Distinguished Service Cross.

 In 1976, Cavazos became the first Mexican American to reach the rank of brigadier general in the U.S. Army.

 Cavazos served with great distinction for thirty-three years, with his final command as head of the U.S. Army Forces Command.
</item 19>

<item 20>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 20>
=== END ITEM id=e0998fb0a3a2f8a2 ===

=== ITEM id=ad98955a4d1df3c9 ===
Gold sentences and facts:
Sentence 0: Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 - 13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
  Fact 0.0: The table lists 17 episodes with first airing on September 13, 1969 and last airing on January 17, 1970.
  Fact 0.1: The table lists 8 episodes with first airing on September 12, 1970 and last airing on October 31, 1970.
  Fact 0.2: The table lists 16 episodes with first airing on September 9, 1978 and last airing on December 23, 1978.

Retrieved items:
<item 1>
List of Scooby-Doo, Where Are You! episodes
5 5 `` Decoy for a Dognapper '' Indian Witch Doctor and Ghost of Geronimo / Buck Masters October 11 , 1969 ( 1969 - 10 - 11 ) When a series of local dognappings
alarms prize - winning dog trainer Buck Masters , the gang offers to have Scooby - Doo pose as a decoy to catch the dognappers . However , their plan works too
well as Scooby is himself dognapped , leading the gang to discover that the dognappers appear to be under the command of a ghostly Indian witch doctor . 6 6 ``
What the Hex Going On ? '' Ghost of Elias Kingston / Stuart Weatherby October 18 , 1969 ( 1969 - 10 - 18 ) The kids pay a visit to their friend Sharon Weatherby
, whose Uncle Stuart has been cursed by the ghost of the family 's neighbor , Elias Kingston . When Uncle Stuart disappears altogether , Mystery , Inc. ventures
into the abandoned and allegedly haunted Kingston Mansion next door , in search of him and the ghost .
</item 1>

<item 2>
List of Scooby-Doo, Where Are You! episodes
Fong , Scare Pair / Mr. Fong 's Henchmen I Can Make You Happy September 19 , 1970 ( 1970 - 09 - 19 ) After attending a Chinese New Year parade , the gang goes
shopping in a curio shop where Daphne buys a golden mask . The gang then visits Mr. Fong , and they soon learn from him that the mask was stolen many centuries
ago from the crypt of a Chinese warlord named Zen Tuo , and now his ghost and his two zombie henchmen want it back . 20 `` Jeepers , It 's the Creeper ''
Creeper / Mr. Carswell Daydreamin ' September 26 , 1970 ( 1970 - 09 - 26 ) While on their way to their high school 's barn dance , the gang comes across a
knocked - out bank guard and his ransacked car . After he mumbles to them some clues , they discover that the local banks have been robbed by a mysterious
zombie - like phantom called the Creeper .
</item 2>

<item 3>
List of Scooby-Doo, Where Are You! episodes
Wickles September 13 , 1969 ( 1969 - 09 - 13 ) While walking home from the movies , Shaggy and Scooby - Doo discover a black suit of armor in a pickup truck ,
and the gang deliver it to the local museum . The kids later break into the museum to search for clues , after learning that the archaeologist who was
transporting the suit is missing , and they find that the knight 's armor has come to life . `` Hassle in the Castle '' Phantom of Vasquez / Bluestone the Great
September 20 , 1969 ( 1969 - 09 - 20 ) The gang goes out on a boating expedition , but gets lost in a fog and crashes their boat on the mysterious Haunted Isle
. They decide to venture to the abandoned Vázquez Castle on the island for help , but instead encounter a transparent phantom running loose , who threatens them
to leave the island and never return .
</item 3>

<item 4>
List of Scooby-Doo, Where Are You! episodes
( 2012 ) Scooby - Doo ! Mask of the Blue Falcon ( 2013 ) Scooby - Doo ! Adventures : The Mystery Map ( 2013 ) Scooby - Doo ! Stage Fright ( 2013 ) Scooby - Doo
! WrestleMania Mystery ( 2014 ) Scooby - Doo ! Frankencreepy ( 2014 ) Scooby - Doo ! Moon Monster Madness ( 2015 ) Scooby - Doo ! and Kiss : Rock and Roll
Mystery ( 2015 ) Lego Scooby - Doo ! Haunted Hollywood ( 2016 ) Scooby - Doo ! and WWE : Curse of the Speed Demon ( 2016 ) Scooby - Doo ! Shaggy 's Showdown (
2017 ) Lego Scooby - Doo ! Blowout Beach Bash ( 2017 ) Scooby - Doo !
</item 4>

<item 5>
List of Scooby-Doo, Where Are You! episodes
( 2015 -- 18 ) Package shows and programming blocks The Scooby - Doo / Dynomutt Hour ( 1976 -- 77 ) Scooby 's All - Star Laff - A-Lympics / Scooby 's All -
Stars ( 1977 -- 78 ) The Richie Rich / Scooby - Doo Show ( 1980 -- 81 ) The Scooby & Scrappy - Doo / Puppy Hour ( 1982 ) Scary Scooby Funnies ( 1984 -- 85 )
Scooby 's Mystery Funhouse ( 1985 -- 86 ) Television films and specials Hanna - Barbera 's All - Star Comedy Ice Revue ( 1978 ) Scooby Goes Hollywood ( 1979 )
Scooby - Doo Meets the Boo Brothers ( 1987 ) Scooby - Doo and the Ghoul School ( 1988 ) Scooby - Doo ! and the Reluctant Werewolf ( 1988 ) Hanna - Barbera 's
50th : A Yabba Dabba Doo Celebration ( 1989 ) Scooby - Doo !
</item 5>

<item 6>
List of Scooby-Doo, Where Are You! episodes
The Willawaw ! '' The Williwaw and Owl Men / Grey Fox and henchmen September 9 , 1978 ( 1978 - 09 - 09 ) While visiting Velma 's Uncle Dave , the gang find out
he has been kidnapped from his home , and that a mysterious Williwaw is haunting the area . 27 `` A Creepy Tangle in the Bermuda Triangle '' Skeleton Men / Dr.
Grimsley September 16 , 1978 ( 1978 - 09 - 16 ) While on a boat flowing down the Gulf Stream , the gang end up in the Bermuda Triangle and discover an airplane
- snatching flying saucer and a trio of Skeleton Men . 28 `` A Scary Night with a Snow Beast Fright '' Snow Beast / Dr. Bapiste September 23 , 1978 ( 1978 - 09
- 23 ) After being invited by Professor Krueger at the North Pole , the gang finds out that he has been captured . After they meet an Eskimo named Chief Minook
, he gets captured as well , and the gang attempts to solve the mystery .
</item 6>

<item 7>
List of Scooby-Doo, Where Are You! episodes
Shaggy later finds a coin inside his pocket from the exhibit , and when the gang go back to return it , they find the mummy has come to life and turned the
professors to stone , and now he wants Shaggy 's coin . 13 13 `` Which Witch is Which ? '' Witch / Zeb Perkins , Zombie / Zeke Perkins December 6 , 1969 ( 1969
- 12 - 06 ) While lost in a swamp , the gang comes across a zombie who spooks them . In the nearby town of Swamp 's End , they learn that a witch nearby brought
the zombie to life , and the gang investigates . 14 14 `` Spooky Space Kook '' Space Kook / Henry Bascombe December 13 , 1969 ( 1969 - 12 - 13 ) The Mystery
Machine runs out of gas in front of a farmhouse , next to an abandoned airfield , which is haunted by a UFO and its ghostly alien driver . 15 15 `` Go Away
Ghost Ship '' Ghost of Redbeard / C.L.
</item 7>

<item 8>
List of Scooby-Doo, Where Are You! episodes
11 11 `` A Gaggle of Galloping Ghosts '' Count Dracula , Werewolf , Frankenstein 's Monster and the Gypsy / Big Bob Oakley , alias `` The Actor '' November 22 ,
1969 ( 1969 - 11 - 22 ) While on their way to Franken Castle , the gang stop to get their fortunes told by a gypsy . She warns them `` they will meet their doom
'' if they go to the castle . The gang goes to the castle anyway , where they are confronted by Count Dracula , Frankenstein 's monster and a Werewolf . 12 12
`` Scooby - Doo and a Mummy , Too '' Mummy of Ankha / Dr. Najib November 29 , 1969 ( 1969 - 11 - 29 ) While visiting a museum , the gang learn about the legend
of Ankha , a 3000 - year - old mummy . Legend had it that the mummy will come back alive and turn people to stone if he is removed from his tomb .
</item 8>

<item 9>
List of Scooby-Doo, Where Are You! episodes
This is initially the series finale and the last episode under the Scooby - Doo , Where Are You ! name until September , 1978 . Season 3 ( 1978 ) ( revival ) (
edit ) Note : Only the first nine episodes of the sixteen episode 1978 season of Scooby - Doo , listed below , were broadcast under the Scooby - Doo , Where are
You ! name . The revival series was canceled afterward , and the remaining seven episodes , that were intended for the revival , were instead broadcast during
the Scooby 's All - Stars block , and all sixteen were rerun during this block and later syndicated as part of The Scooby - Doo Show . See List of The Scooby -
Doo Show episodes for the entire season run and The Scooby - Doo Show for proper production credits . No . overall No. in season Title Villain ( s ) Original
air date 26 `` Watch Out ! The Willawaw ! ''
</item 9>

<item 10>
List of Scooby-Doo, Where Are You! episodes
21 `` Scooby 's Night with a Frozen Fright '' Caveman / Professor Wayne Seven Days a Week October 3 , 1970 ( 1970 - 10 - 03 ) While out fishing , Shaggy and
Scooby - Doo hook a two - million - year - old caveman frozen in a block of ice , which the gang learns was lost at sea during a violent storm . They take the
caveman to the Oceanland aquarium , but when someone melts the ice block and the caveman goes on the rampage , the gang decides to stick around and investigate
. 22 5 `` Haunted House Hang - Up '' Headless Spectre / Penrod Stillwall , Phantom / Asa Shanks Love the World October 10 , 1970 ( 1970 - 10 - 10 ) The Mystery
Machine overheats in front of an old spooky mansion , and the gang goes to look for help , but finds out that the house is being haunted by the Headless Spectre
, a terrifying phantom with no head . The mystery gets even stranger when they begin to hear knocking sounds and clues leading to a treasure .
</item 10>

<item 11>
List of Scooby-Doo, Where Are You! episodes
is a Saturday morning cartoon produced by Hanna - Barbera . Contents ( hide ) 1 Series overview 2 Episodes 2.1 Season 1 ( 1969 -- 70 ) 2.2 Season 2 ( 1970 ) 2.3
Season 3 ( 1978 ) ( Revival ) 3 References Series overview ( edit ) Season Episodes Originally aired First aired Last aired 17 September 13 , 1969 ( 1969 - 09 -
13 ) January 17 , 1970 ( 1970 - 01 - 17 ) 8 September 12 , 1970 ( 1970 - 09 - 12 ) October 31 , 1970 ( 1970 - 10 - 31 ) 16 September 9 , 1978 December 23 , 1978
Episodes ( edit ) Season 1 ( 1969 -- 70 ) ( edit ) No . overall No. in season Title Villain ( s ) Original air date `` What a Night for a Knight '' Black Knight
/ Mr.
</item 11>

<item 12>
List of Scooby-Doo, Where Are You! episodes
The only way to claim the inheritance is for Scooby , and the other four heirs to stay the night in the Colonel 's mansion -- which they quickly learn is
haunted by two phantom shadows . Note : In `` Scoobynatural , '' a season 13 episode of The CW horror fantasy show Supernatural , protagonists Sam and Dean
Winchester along with the angel Castiel get sucked into this episode of Scooby - Doo by an actual ghost where they team up with the Scooby Gang to solve the
mystery . 17 17 `` That 's Snow Ghost '' Snow Ghost / Mr. Greenway January 17 , 1970 ( 1970 - 01 - 17 ) While on a skiing vacation at Wolf 's End Lodge , the
kids are scared by the ghost of a Yeti , called the Snow Ghost , who is believed to turn anyone he captures into ghosts . In search of clues , the gang
eventually meet a Tibetan hermit who thinks he is responsible for summoning the monster . Season 2 ( 1970 ) ( edit ) No . overall No.
</item 12>

<item 13>
List of Scooby-Doo, Where Are You! episodes
episodes ( 1969 -- 1970 ) The New Scooby - Doo Movies episodes ( 1972 -- 73 ) The Scooby - Doo Show episodes ( 1976 -- 78 ) Scooby - Doo and Scrappy - Doo (
1979 -- 1980 ) Scooby - Doo and Scrappy - Doo ( 1980 -- 82 ) The New Scooby and Scrappy - Doo Show / The New Scooby - Doo Mysteries ( 1983 -- 84 ) The 13 Ghosts
of Scooby - Doo ( 1985 ) A Pup Named Scooby - Doo episodes ( 1988 -- 1991 ) What 's New , Scooby - Doo ? episodes ( 2002 -- 06 ) Shaggy & Scooby - Doo Get a
Clue ! episodes ( 2006 -- 08 ) Scooby - Doo ! Mystery Incorporated episodes ( 2010 -- 13 ) Be Cool , Scooby - Doo !
</item 13>

<item 14>
List of Scooby-Doo, Where Are You! episodes
9 9 `` The Backstage Rage '' Phantom Puppeteer / Mr. Pietro November 8 , 1969 ( 1969 - 11 - 08 ) While getting a pizza , Shaggy and Scooby - Doo come across a
violin case filled with counterfeit money . While Scooby is distracted by a dog puppet , the case of money is stolen away . Shaggy , Scooby , and the rest of
the gang find a string puppet controller at the scene and follow it to the local puppet theater , where they uncover a counterfeiting operation , controlled by
a spooky puppet master . 10 10 `` Bedlam in the Big Top '' Ghost Clown / Harry the Hypnotist November 15 , 1969 ( 1969 - 11 - 15 ) Mystery , Inc. meets a
strongman and a midget , both on the run from a circus allegedly haunted by a ghost clown . The gang goes to the circus grounds to investigate , but several of
them fall victim to the Ghost Clown 's powers of hypnotism .
</item 14>

<item 15>
List of Scooby-Doo, Where Are You! episodes
Blowout Beach Bash ( 2017 ) Scooby - Doo ! & Batman : The Brave and the Bold ( 2018 ) Live - action films Scooby - Doo ( 2002 ) 2 : Monsters Unleashed ( 2004 )
The Mystery Begins ( 2009 ) Curse of the Lake Monster ( 2010 ) Daphne & Velma ( 2018 ) Video games Scooby - Doo ( 1986 ) Mystery ( 1995 ) Mystery of the Fun
Park Phantom ( 1999 ) Mystery Adventures ( 2000 ) Classic Creep Capers ( 2000 ) The Cyber Chase ( 2001 ) Night of 100 Frights ( 2002 ) Mystery Mayhem ( 2004 )
Unmasked ( 2005 ) Who 's Watching Who ?
</item 15>

<item 16>
List of Scooby-Doo, Where Are You! episodes
in Arabian Nights ( 1994 ) Scooby - Doo : Behind the Scenes ( 1998 ) Night of the Living Doo ( 2001 ) Scooby - Doo ! Spooky Games ( 2012 ) Scooby - Doo !
Haunted Holidays ( 2012 ) Scooby - Doo ! and the Spooky Scarecrow ( 2013 ) Scooby - Doo ! Mecha Mutt Menace ( 2013 ) Scooby - Doo ! Ghastly Goals ( 2014 )
Scooby - Doo ! and the Beach Beastie ( 2015 ) Lego Scooby - Doo ! Knight Time Terror ( 2015 ) Direct - to - video films Scooby - Doo on Zombie Island ( 1998 )
Scooby - Doo ! and the Witch 's Ghost ( 1999 ) Scooby - Doo and the Alien Invaders ( 2000 ) Scooby - Doo and the Cyber Chase ( 2001 ) Scooby - Doo ! and the
Legend of the Vampire ( 2003 ) Scooby - Doo !
</item 16>

<item 17>
List of Scooby-Doo, Where Are You! episodes
7 7 `` Never Ape an Ape Man '' Ape Man / Carl October 25 , 1969 ( 1969 - 10 - 25 ) The gang get jobs as extras on Daphne 's uncle John 's set of his new movie
The Ape Man of Forbidden Mountain , based on the legend of an ape man . However , the legend soon comes true and the ape man terrorizes the set and the gang . 8
8 `` Foul Play in Funland '' Charlie the Funland Robot controlled by Sarah Jenkins November 1 , 1969 ( 1969 - 11 - 01 ) The gang notice that the carnival
Funland appears to be operating by itself , so they go to investigate . They soon discover a crazy robot running loose , but when they notify the caretaker , he
and his wife are rebuffed , convincing the kids to solve the mystery . 9 9 `` The Backstage Rage '' Phantom Puppeteer / Mr.
</item 17>

<item 18>
List of Scooby-Doo, Where Are You! episodes
banner , as the revival series was cancelled . 35 10 `` The Creepy Creature of Vulture 's Claw '' Mantis Creature / Professor Greer November 11 , 1978 ( 1978 -
11 - 11 ) The gang discovers a humanoid mantis creature roaming around Vulture 's Claw Botanical Gardens . 36 11 `` The Diabolical Disc Demon '' The Phantom /
Ace Decade November 18 , 1978 ( 1978 - 11 - 18 ) The kids discovers the Diabolical Disc Demon . He wants a half - finished song of a missing writer and will
stop at nothing to get it . 37 12 `` Scooby 's Chinese Fortune Kooky Caper '' Moon Monster / Uncle Chin November 25 , 1978 ( 1978 - 11 - 25 ) The gang runs into
The Moon Monster . There are rumors that if you run into his shadow , you will be turned into stone .
</item 18>

<item 19>
List of Scooby-Doo, Where Are You! episodes
`` A Clue for Scooby - Doo '' Ghost of Captain Cutler / Captain Cutler September 27 , 1969 ( 1969 - 09 - 27 ) The kids ' beach party is interrupted by a ghost
in a glowing deep sea - diving suit , who they think is connected with the disappearance of several yachts . The mystery leads the gang to a bay known as `` The
Graveyard of Ships '' where they have a run - in with the ghost . `` Mine Your Own Business '' Miner 49er / Hank October 4 , 1969 ( 1969 - 10 - 04 ) Thanks to
Shaggy reading the map upside down , the sleuths end up in Gold City , an old mining town , haunted by the ghost of a miner from 1849 who is said to wander the
mines looking for the last vein of gold .
</item 19>

<item 20>
List of Scooby-Doo, Where Are You! episodes
24 7 `` Who 's Afraid of the Big Bad Werewolf ? '' Ghost of Silas Long the Werewolf / Sheep Rustler Tell Me , Tell Me October 24 , 1970 ( 1970 - 10 - 24 ) Out
on a camping trip , the gang hears the sounds of a wolf , so they decide to follow wolf - like tracks to the open and empty grave of Silas Long , who was
supposedly a werewolf . They follow his tracks further to an old abandoned sawmill filled with wool , empty barrels , and the werewolf ghost himself . 25 8 ``
Do n't Fool with a Phantom '' Wax Phantom / Roger Steven Pretty Mary Sunlight October 31 , 1970 ( 1970 - 10 - 31 ) While participating in the Johnny Sands Dance
Game Show at the local TV station , the teens encounter a phantom made of wax , who steals a safe full of money and kidnaps the station manager . Is the phantom
a hoax , or the result of a curse from an old station employee seeking revenge for the cancellation of his show ?
</item 20>
=== END ITEM id=ad98955a4d1df3c9 ===

=== ITEM id=f294c9a927f5782f ===
Gold sentences and facts:
Sentence 0: Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 . A sequel , Deadpool 3 , is in development .
  Fact 0.0: Deadpool 2 is scheduled to be released in the United States on May 18, 2018.
  Fact 0.1: A sequel, Deadpool 3, is in development.

Retrieved items:
<item 1>
Deadpool 2
During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident . Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 .
A sequel , Deadpool 3 , is in development . Contents ( hide ) 1 Premise 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 4
Music 5 Release 5.1 Marketing 6 Box office projection 7 Sequel 8 References 9 External links Premise Deadpool forms a team of mutants called the X-Force to
protect young mutant Russell from the time - traveling soldier Cable . Cast Ryan Reynolds as Wade Wilson / Deadpool : A wisecracking mercenary with accelerated
healing but severe scarring over his body after undergoing an experimental regenerative mutation . He forms the X-Force , a team of mutants . Josh Brolin as
Nathan Summers / Cable : A time travelling cybernetic mutant soldier , `` in many ways the opposite of Deadpool '' .
</item 1>

<item 2>
Deadpool 2
The film is directed by David Leitch from a script by Rhett Reese , Paul Wernick , and Ryan Reynolds , with Reynolds starring in the title role alongside Josh
Brolin , Morena Baccarin , Julian Dennison , Zazie Beetz , T.J. Miller , Brianna Hildebrand , Jack Kesy , and Stefan Kapičić . In Deadpool 2 , Deadpool forms
the team X-Force to protect a young mutant from Cable . Plans for a sequel to Deadpool began before that film 's release , and were confirmed in February 2016 .
Though the original creative team of Reynolds , Reese , Wernick , and director Tim Miller were quickly set to return for the second film , Miller left the
project in October 2016 due to creative differences with Reynolds , and was soon replaced by Leitch . An extensive casting search took place to fill the role of
Cable , with Brolin ultimately cast ; the casting of Beetz as Domino was also noteworthy . Filming took place in British Columbia , Canada , from June to
October 2017 . During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident .
</item 2>

<item 3>
*Deadpool 2*, directed by David Leitch after Tim Miller’s departure, stars Ryan Reynolds, Josh Brolin, Zazie Beetz, and Julian Dennison; Deadpool forms X-Force
to protect Russell from Cable. Rogue absorbs memories, personalities, and powers through touch; her story includes joining the X-Men, a relationship with
Gambit, and later leadership. Other notes cover Emma Frost defeating Astrid Bloom, Broo’s recovery, and characters including Barbarus, Barbican
</item 3>

<item 4>
Deadpool 2’s release moved from June 1 to May 18, 2018. Six days of Vancouver reshoots under the working title Daisy added audience-favorite material,
especially featuring Cable and Domino; test scores reportedly reached 98/100, versus 91 for the original. Two hours of filming in Los Angeles captured a secret
cameo. Trailers revealed Terry Crews as Bedlam, Rob Delaney as Peter, Bill Skarsgård, and Lewis Tan as Sh
</item 4>

<item 5>
Directed by David Leitch and written by Rhett Reese, Paul Wernick, and Ryan Reynolds, *Deadpool 2* stars Reynolds alongside Josh Brolin as Cable, Zazie Beetz as
Domino, and others. Deadpool forms X-Force to protect a young mutant from Cable. After director Tim Miller left over creative differences with Reynolds, Leitch
replaced him. Filming took place in British Columbia from June to October 2017; stunt performer Joi “SJ” Harris died
</item 5>

<item 6>
Deadpool 2
In January 2018 , the film 's release was moved up to May 18 , 2018 . A month later , Terry Crews was revealed to have a role in the film , the character
Shatterstar was confirmed to be appearing , and the production returned to Vancouver for six days of reshoots under a new working title , Daisy . While some
reports emerged by mid-March claiming that the reshoots were due to poor audience responses during test screenings of the film , and consisted of sweeping
changes , the film was soon confirmed to be testing better than the original did , up to 98 out of 100 over three different tests ( compared to a maximum score
of 91 during tests of the first film ) . Because of this , the reshoots were adding more of the elements that audiences responded positively to , including
additional material featuring Cable and Domino . By the end of the month , two hours - worth of filming had taken place in Los Angeles for a then - secret cameo
appearance , and the film 's first full trailer was released .
</item 6>

<item 7>
Deadpool 2
As part of a promotion for the film with beverage company Mike 's Harder , Sister Margaret 's School for Wayward Girls -- the fictional bar featured in the
films -- will be emulated in pop - ups at the Alligator Lounge in New York from April 26 -- 28 and the Slipper Clutch in Los Angeles from May 10 -- 12 . The pop
- ups will respectively serve pizza and chimichangas , traditionally Deadpool 's favorite food , as well as Deadpool - inspired Harder drinks . The campaign
also includes the chance to win a trip to the film 's premiere through Harder , and the Los Angeles pop - up will benefit the nonprofit DTLA Film Festival . Box
office projection Initial box office projections for the film in March 2018 expected it to gross $100 million over its opening weekend in the United States and
Canada , with a final domestic total expected to be lower than that of the first film ( $363 million ) at around $242 million . On April 20 , 2018 , both
Fandango and Regal Cinemas announced that Deadpool 2 was the best pre-selling R - rated film in their respective histories .
</item 7>

<item 8>
Deadpool 2
Retrieved December 16 , 2017 . External links Official website Deadpool 2 on IMDb Deadpool Fabian Nicieza Rob Liefeld Supporting characters Agent X Avengers
Blind Al Bob , Agent of Hydra Sandi Brandenberg Cable Copycat Death Domino Emrys Killebrew Negasonic Teenage Warhead Outlaw Shiklah Siryn Spider - Man Weasel
Wolverine X-Men Antagonists Ajax Black Box Black Swan Black Talon Black Tom Cassidy Bullseye Doctor Bong Dracula Hit - Monkey Flag - Smasher Juggernaut Madcap
Sabretooth Slayback Taskmaster T - Ray Thanos Trapster Typhoid Mary Publications Cable & Deadpool Mrs. Deadpool and the Howling Commandos Wolverine and Deadpool
In other media Deadpool ( video game ) Deadpool ( film ) accolades box office records soundtrack No Good Deed Deadpool 2 Related articles 5 Ronin Gwenpool Mercs
for Money X-Force Deathstroke X-Men in other media Films X-Men X2 X-Men : The Last Stand soundtrack X-Men Origins : Wolverine X-Men : First Class The Wolverine
X-Men : Days of Future Past Deadpool soundtrack X-Men : Apocalypse Logan Deadpool 2 X-Men : Dark Phoenix The New Mutants Development of Gambit Characters
</item 8>

<item 9>
Deadpool 2
Retrieved November 21 , 2017 . Jump up ^ Couch , Aaron ; McMillan , Graeme ; Parker , Ryan ; Nicieza , Fabian ( November 15 , 2017 ) . `` ' Deadpool 2 '
Delivered Something Completely Out of Left Field '' . The Hollywood Reporter . Archived from the original on November 16 , 2017 . Retrieved November 16 , 2017 .
Jump up ^ Haring , Bruce ( February 4 , 2018 ) . `` ' Deadpool 2 ' Skips Expensive Trailer , Live Tweets Through The Super Bowl '' . Deadline.com . Archived
from the original on February 5 , 2018 . Retrieved February 5 , 2018 . Jump up ^ Mendelson , Scott ( March 22 , 2018 ) . `` Witty ( But Generic ) ' Deadpool 2 '
Trailer Finally Spills The Beans '' . Forbes . Archived from the original on March 23 , 2018 . Retrieved March 23 , 2018 .
</item 9>

<item 10>
*Deadpool 2* was confirmed in 2016 with Ryan Reynolds and director Tim Miller returning, but reported creative disagreements led David Leitch to take over as
director. The film’s release was moved earlier, while *New Mutants* was delayed to 2019. *Deadpool 2* later underwent Vancouver reshoots under the working title
“Daisy”; reports said it scored higher than the original in test screenings and described material added during reshoots.
</item 10>

<item 11>
Deadpool 2
Reynolds , a fan of Leitch 's John Wick , said the director `` really understands those Deadpool sensibilities and where we need to take the franchise from here
. '' He added that Leitch `` can make a movie on an ultra tight minimal budget look like it was shot for 10 -- 15 times what it cost . '' Pre-production Reese
and Wernick had completed multiple drafts of the script by January 2017 , saying , `` It 's taken different twists and turns , but it 's really coalescing '' ;
the film was still on track to begin filming that year . The pair felt a responsibility to explore the team X-Force , which includes Deadpool , Cable , and
Domino in the comics , with Reese saying the sequel 's purpose `` is not to set up X-Force ( but ) it will likely set up X-Force . '' He did clarify that though
the film will be `` populated with a lot of characters ... it is still Deadpool 's movie '' .
</item 11>

<item 12>
Deadpool 2
Josh Brolin emerged as a `` surprise contender '' to play Cable in April , ahead of Shannon and Harbour , and was officially cast in the role . Brolin also
portrays the Marvel Comics character Thanos , in the Marvel Cinematic Universe . Leslie Uggams confirmed that she would be reprising her role of Blind Al from
the first film , while Fox gave the sequel a June 1 , 2018 release date . Noting the release date , Leitch wanted to ensure that the film `` was worthy of a
summer tentpole movie , and we knew we were going to be wedged in between some big films '' , specifically wanting to expand the action and make the general
feeling of the film `` bigger '' than the first one . However , he wanted the film to have the same DNA as the original `` in terms of the tone , and the fun
... I love that challenge '' of combining that with the increased scope . The film uses Deadpool 's fourth wall - breaking to reference this release period ,
with Leitch calling these comments `` definitely fresh and timely when they come up . ''
</item 12>

<item 13>
*Deadpool 2* was an upcoming 2018 American sequel and X-Men spin-off, categorized as a superhero action comedy, black comedy, and vigilante film. It was filmed
in Vancouver, set partly in Westchester County, and associated with IMAX, metafiction, and themes of cancer.
</item 13>

<item 14>
Deadpool 2
Retrieved June 13 , 2017 . ^ Jump up to : Marsan , Eddie ( @ eddiemarsan ) ( August 23 , 2017 ) . `` The kids visited me at work on # Deadpool2. Ryan made them
feel so special . I 'm officially the coolest Dad in the world '' ( Tweet ) . Archived from the original on August 23 , 2017 . Retrieved August 23 , 2017 -- via
Twitter . Jump up ^ Chitwood , Adam ( September 15 , 2015 ) . `` Simon Kinberg on ' Deadpool ' Rough Cut , Sequel Talks , and Cable '' . Collider.com . Archived
from the original on May 24 , 2017 . Retrieved September 18 , 2015 . Jump up ^ Gonzales , Umberto ( February 26 , 2016 ) . `` EXCLUSIVE : Guess WHO Else Is
Coming In The DeadPool Sequel ! '' . Heroic Hollywood . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 .
</item 14>

<item 15>
*Deadpool 2* is a 20th Century Fox superhero film directed by David Leitch, written by Rhett Reese, Paul Wernick, and Ryan Reynolds, and based on the Marvel
character created by Rob Liefeld and Fabian Nicieza. A sequel to *Deadpool* and the intended 11th X-Men film, it stars Reynolds, Josh Brolin, Morena Baccarin,
Julian Dennison, and Zazie Beetz. Its U
</item 15>

<item 16>
Deadpool 2
Officially titling the film Deadpool 2 , the trailer also revealed that Crews was portraying Bedlam ; that Delaney was in the film , portraying Peter ; and that
Bill Skarsgård also had a role . The film 's final trailer , released a month later , confirmed that Lewis Tan would portray Shatterstar , joining Domino ,
Bedlam , and Peter as members of the X-Force in the film . Music Deadpool composer Junkie XL chose not to return for the sequel due to Miller 's departure . In
October 2017 , Tyler Bates was hired to write the score for the film . Release Deadpool 2 is set to be released in the United States on May 18 , 2018 . It was
previously scheduled for release on June 1 of that year . Marketing For the Fox presentation at CineEurope 2017 in June , Reynolds made a video message
featuring himself in costume as Deadpool from the film 's set . The first teaser poster , which pays homage to Norman Rockwell 's 1943 painting Freedom from
Want , was released that November .
</item 16>

<item 17>
*Deadpool 2* was developed after Fox green-lit a sequel with Ryan Reynolds and writers Rhett Reese and Paul Wernick. Tim Miller left amid creative differences,
and David Leitch directed. Filmed in British Columbia in 2017, it stars Reynolds, Josh Brolin as Cable, Zazie Beetz as Domino, and Julian Dennison as Russell;
Deadpool forms X-Force to protect Russell from Cable. Returning characters include Colossus, Negasonic Teenage
</item 17>

<item 18>
Deadpool 2
Deadpool 2 - wikipedia Deadpool 2 Jump to : navigation , search Deadpool 2 Teaser poster Directed by David Leitch Produced by Simon Kinberg Ryan Reynolds Lauren
Shuler Donner Written by Rhett Reese Paul Wernick Ryan Reynolds Based on Deadpool by Rob Liefeld Fabian Nicieza Starring Ryan Reynolds Josh Brolin Morena
Baccarin Julian Dennison Zazie Beetz T.J. Miller Brianna Hildebrand Jack Kesy Stefan Kapičić Music by Tyler Bates Cinematography Jonathan Sela Edited by Craig
Alpert Elísabet Ronaldsdóttir Production company Marvel Entertainment The Donners ' Company Genre Films Distributed by 20th Century Fox Release date May 18 ,
2018 ( 2018 - 05 - 18 ) ( United States ) Country United States Language English Deadpool 2 is an upcoming American superhero film based on the Marvel Comics
character Deadpool , distributed by 20th Century Fox . It is intended to be the eleventh installment in the X-Men film series , and a sequel to the 2016 film
Deadpool .
</item 18>

<item 19>
*Deadpool 2* follows Wade Wilson/Deadpool, played by Ryan Reynolds, as he forms the X-Force to protect young mutant Russell from time-traveling soldier Cable,
played by Josh Brolin. During filming, stunt performer Joi “SJ” Harris died in a motorcycle accident. The film was scheduled for U.S. release on May 18, 2018,
and *Deadpool 3* was in development.
</item 19>

<item 20>
Deadpool 2
By April 26 , opening weekend industry projections had reached upwards of $150 million . Sequel By November 2016 , with development underway on Deadpool 2 , Fox
was also planning Deadpool 3 , which was said to include the team X-Force . With the confirmation that Leitch would direct Deadpool 2 , it was revealed that Fox
was looking for a separate filmmaker to direct Deadpool 3 . In March 2017 , Reese clarified that though Deadpool 2 sets - up the X-Force team , a future film
focused on the team would be separate from Deadpool 3 , `` so I think we 'll be able to take two paths . ( X-Force ) is where we 're launching something bigger
, but then ( Deadpool 3 is ) where we 're contracting and staying personal and small . '' After the proposed acquisition of 21st Century Fox by Disney was
announced in December 2017 , Disney CEO Bob Iger said that Deadpool would be integrated with the Marvel Cinematic Universe under Disney , and that the company
would be willing to make future R - rated Deadpool films `` as long as we let the audiences know what 's coming '' .
</item 20>
=== END ITEM id=f294c9a927f5782f ===
