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

=== ITEM id=d53bd1df5689cac4 ===
Gold sentences and facts:
Sentence 0: The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.
  Fact 0.0: The Battle of Saipan was a battle of the Pacific campaign of World War II.
  Fact 0.1: The Battle of Saipan was fought on the island of Saipan in the Mariana Islands.
  Fact 0.2: The Battle of Saipan was fought from 15 June to 9 July 1944.
Sentence 1:  The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
  Fact 1.0: The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division were commanded by Lieutenant General Holland Smith.
  Fact 1.1: The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division defeated the 43rd Infantry Division of the Imperial Japanese Army.
  Fact 1.2: The 43rd Infantry Division of the Imperial Japanese Army was commanded by Lieutenant General Yoshitsugu Saito.
Sentence 2:  It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.
  Fact 2.0: The battle referred to here was fought by American and Filipino forces against Japanese troops.
  Fact 2.1: The battle referred to here took place in Manila, the capital city of the Philippines.

Retrieved items:
<item 1>
Battle of Manila (1945)
The Battle of Manila (February 3, 1945 – March 3, 1945) was a major battle of the Philippine campaign of 1944-45, during the Second World War.

 It was fought by American and Filipino forces against Japanese troops in Manila, the capital city of the Philippines.

 The month-long battle, which resulted in the death of over 100,000 civilians and the complete devastation of the city, was the scene of the worst urban
fighting in the Pacific theater.

 Japanese forces committed mass murder against Filipino civilians during the battle.

 Along with massive loss of life, the battle also destroyed architectural and cultural heritage dating back to the city's foundation.

 The battle ended the almost three years of Japanese military occupation in the Philippines (1942–1945).

 The city's capture was marked as General Douglas MacArthur's key to victory in the campaign of reconquest.
</item 1>

<item 2>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 2>

<item 3>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 3>

<item 4>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 4>

<item 5>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 5>

<item 6>
William K. MacNulty
William Kirk MacNulty (May 22, 1892 - August 3, 1964) was a U. S. Marine with a long and distinguished record.

 He was a young U.S. Marine Corps Second Lieutenant during World War One and saw action at the Battle of the Argonne Forest.

 He served as a captain during the Second U.S. Nicaraguan Campaign (1926–33).

 During the Second World War as Lieutenant Colonel he commanded the U.S. Marine Corps defense of Guam against overwhelming Imperial Japanese forces during the
First Battle of Guam.

 He was incarcerated by the Japanese as a prisoners of war.

 He was promoted to Brigadier General during captivity and retired from military service in 1946.

 He is buried at the Golden Gate National Cemetery in San Bruno, San Mateo County, California.
</item 6>

<item 7>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 7>

<item 8>
Battle of Bataan
The surrender at Bataan, with 76,000 soldiers surrendering in the Philippines altogether, was the largest in American and Filipino military histories, and was
the largest United States surrender since the American Civil War's Battle of Harper's Ferry.

 Soon afterwards, Filipino and American prisoners of war were forced into the Bataan Death March.
</item 8>

<item 9>
Japanese 20mm Cannon Blockhouse
The Japanese 20mm Cannon Blockhouse is one of many relics of World War II on the island of Saipan in the Northern Mariana Islands.

 It is a concrete blockhouse, semi-circular in shape with a diameter of about 6 m .

 Its walls are 1.22 m thick with four firing ports large enough to accommodate 20mm cannons, originally equipped with steel sliding shutters.

 A steel door 25 mm thick provides access to the structure at the rear, sheltered by a concrete wall and covered defensively by a machine gun port.

 The blockhouse is located near the center of what is locally called Big Agingan Beach (Unai Dankulo Agingan), on the south coast of the island, about 20 m from
the shore.

 It was built in some haste by the Japanese forces defending Saipan in 1944, and was captured by Allied forces early in the Battle of Saipan.
</item 9>

<item 10>
Second Battle of Fort Wagner
The Second Battle of Fort Wagner, also known as the Second Assault on Morris Island or the Battle of Fort Wagner, Morris Island, was fought on July 18, 1863,
during the American Civil War.

 Union Army troops commanded by Brig. Gen. Quincy Gillmore, launched an unsuccessful assault on the Confederate fortress of Fort Wagner, which protected Morris
Island, south of Charleston Harbor.

 The battle came one week after the First Battle of Fort Wagner.
</item 10>

<item 11>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 11>

<item 12>
Operation Kikusui
Operation Kikusui (菊水作戦 , Kikusui sakusen ) was a series of suicidal air attacks by Imperial Japanese forces during the Battle of Okinawa against Allied fleets
in the waters around Okinawa, as part of Operation Ten-Go.

 The name of the operation, "Kikusui", comes from the hata-jirushi of the samurai Kusunoki Masashige.
</item 12>

<item 13>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 13>

<item 14>
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 14>

<item 15>
Maryland Campaign
The Maryland Campaign—or Antietam Campaign—occurred September 4–20, 1862, during the American Civil War.

 Confederate Gen. Robert E. Lee's first invasion of the North was repulsed by the Army of the Potomac under Maj. Gen. George B. McClellan, who moved to
intercept Lee and his Army of Northern Virginia and eventually attacked it near Sharpsburg, Maryland.

 The resulting Battle of Antietam was the bloodiest single-day battle in American history and is widely considered one of the major turning points of the war.
</item 15>

<item 16>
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
</item 16>

<item 17>
Battle of Bataan
The Battle of Bataan (7 January – 9 April 1942) represented the most intense phase of Imperial Japan's invasion of the Philippines during World War II.

 In January 1942, forces of the Imperial Japanese Army and Navy invaded Luzon along with several islands in the Philippine Archipelago after the bombing of the
American naval base at Pearl Harbor.

 The commander-in-chief of all Filipino and American forces in the islands, General Douglas MacArthur, consolidated all of his Luzon-based units on the Bataan
Peninsula to fight against the Japanese invaders.

 By this time, the Japanese controlled nearly all of Southeast Asia.

 The Bataan peninsula and the island of Corregidor were the only remaining Allied strongholds in the region.

 Despite a lack of supplies, Filipino and American forces managed to fight the Japanese for three months, engaging them initially in a fighting retreat
southward.

 As the combined Filipino and American forces made a last stand, the delay cost the Japanese valuable time and prevented immediate victory across the Pacific.
</item 17>

<item 18>
Battle of Manila (1898)
The Battle of Manila, sometimes called the Mock Battle of Manila, was a land engagement which took place in Manila on August 13, 1898, at the end of the
Spanish–American War, four months after the decisive victory by Commodore Dewey's Asiatic Squadron at the Battle of Manila Bay.

 The belligerents were Spanish forces led by Governor-General of the Philippines Fermín Jáudenes, and American forces led by United States Army Brigadier
General Wesley Merritt and United States Navy Commodore George Dewey.

 American forces were supported by units of the Philippine Revolutionary Army, led by Emilio Aguinaldo.
</item 18>

<item 19>
Battle of Manila (1574)
The Battle of Manilla (1574) was a battle in the Manila area mainly in the location of what is now Parañaque between Chinese pirates, led by Limahong and the
Spanish colonial forces and their native allies.

 The battle occurred on November 29, 1574 when Limahong's fleet landed in the town of Parañaque and from there, began to assault the fortifications of
Intramuros.

 Initially, the inhabitants where disorganized and Limahong's forces routed them.

 Furthermore, the Chinese killed the Master-of-Camp of the Spanish, Martin De Goiti.

 This caused them to delay their assault on Manila as Martin de Goiti's house was an obstacle in their march.

 However, upon the arrival of a certain Filipino hero called, Galo, resistance started to organize.

 Under Galo's command, they were able to resist China-born Limahong until Mexico-born Juan de Salcedo arrived from Ilocos with 300 Ilocano Warriors and Limahong
was defeated and eventually forced to retreat.

 Thereafter Limahong abandoned his plans to invade Manila and instead, set up a temporary kingdom in Pangasinan.
</item 19>

<item 20>
Battle of Prek Klok II
The Battle of Prek Klok II occurred on March 10, 1967, during Operation Junction City when American military forces were conducting a search and destroy
operation against the Viet Cong forces in Tay Ninh Province west of the capital of South Vietnam, Saigon.

 During the course of the operation they had already had a significant engagement in the Battle of Prek Klok I.

 During the night, Artillery Fire Support Patrol Base II at Prek Klok was attacked by two communist battalions, resulting in a short battle.

 This was the second major battle of Operation Junction City.

 The communists started by mortaring the base and launching anti-tank fire at the armored personnel carriers (APCs) surrounding the base.

 Attacks came from the north and east, followed by an infantry charge out of wooded areas from the southwest.

 With the help of air strikes from nearby planes, as well as artillery and ample supplies flown in by helicopter, the Americans easily repelled the communist
attack, which consisted of two battalions.

 The Americans killed 197 communists but lost only three of their men.
</item 20>
=== END ITEM id=d53bd1df5689cac4 ===

=== ITEM id=bf1dc89b3bca40ff ===
Gold sentences and facts:
Sentence 0: Character Actor Job House Song ( s ) Miss Hoolie Julie Wilson Nimmo Nursery teacher Green house Nursery Song : Everybody everyone Day off song : What do you want to do today ( Series 1 -- 2 ) Strike up the band ( Series 3 -- 4 ) Archie the Inventor Miles Jupp Inventor Pink castle I 'm Archie the Inventor ( Series 1 - 4 ) Great Inventions , Groovy Solutions ( Series 3 -- 4 ) Josie Jump Buki Akib ( series 1 - 2 ) Kasia Haddad ( Series 3 -- 4 ) Fitness instructor Yellow house Josie Jump is My Name ( Jump a Little Higher ) ( Series 1 - 4 ) Cheer You Up ( Series 3 -- 4 ) Edie McCredie Juliet Cadzow Bus driver Blue garage / house When I Honk My Horn ( Series 1 - 4 ) Let Me Take You on a Journey ( Series 3 -- 4 ) PC Plum Andrew Agnew Policeman Black and white police station I 'm PC Plum ( Series 1 -- 4 ) Follow the Clue ( Series 3 -- 4 ) Spencer the Painter Rodd Christensen Painter / Musician Orange house Climbing Up My Musical Ladder ( Series 1 -- 4 ) If You Need a Little Rhythm ( Series 3 -- 4 ) Suzie Sweet Mary Riggans Shop and café workers Red shop I 'm Suzie Sweet , I 'm Penny Pocket ( Series 1 -- 4 ) Suzie 's Cooking ( Series 3 -- 4 ) Penny Pocket Kim Tserkezie I 'm Suzie Sweet , I 'm Penny Pocket ( Series 1 -- 4 ) Sort It ( Series 3 -- 4 )
  Fact 0.0: Miss Hoolie is played by Julie Wilson Nimmo.
  Fact 0.1: Miss Hoolie's job is nursery teacher.
  Fact 0.2: Miss Hoolie's house is the Green house (Nursery).
  Fact 0.3: Miss Hoolie's Nursery Song is Everybody everyone.
  Fact 0.4: Miss Hoolie's Day off song is What do you want to do today (Series 1-2).
  Fact 0.5: Miss Hoolie's Day off song is Strike up the band (Series 3-4).
  Fact 0.6: Archie the Inventor is played by Miles Jupp.
  Fact 0.7: Archie the Inventor's job is inventor.
  Fact 0.8: Archie the Inventor's house is the Pink castle.
  Fact 0.9: Archie the Inventor's song is I'm Archie the Inventor (Series 1-4).
  Fact 0.10: Archie the Inventor's song is Great Inventions, Groovy Solutions (Series 3-4).
  Fact 0.11: Josie Jump is played by Buki Akib in Series 1-2.
  Fact 0.12: Josie Jump is played by Kasia Haddad in Series 3-4.
  Fact 0.13: Josie Jump's job is fitness instructor.
  Fact 0.14: Josie Jump's house is the Yellow house.
  Fact 0.15: Josie Jump's song is Josie Jump is My Name (Jump a Little Higher) (Series 1-4).
  Fact 0.16: Josie Jump's song is Cheer You Up (Series 3-4).
  Fact 0.17: Edie McCredie is played by Juliet Cadzow.
  Fact 0.18: Edie McCredie's job is bus driver.
  Fact 0.19: Edie McCredie's house is the Blue garage / house.
  Fact 0.20: Edie McCredie's song is When I Honk My Horn (Series 1-4).
  Fact 0.21: Edie McCredie's song is Let Me Take You on a Journey (Series 3-4).
  Fact 0.22: PC Plum is played by Andrew Agnew.
  Fact 0.23: PC Plum's job is policeman.
  Fact 0.24: PC Plum's house is the Black and white police station.
  Fact 0.25: PC Plum's song is I'm PC Plum (Series 1-4).
  Fact 0.26: PC Plum's song is Follow the Clue (Series 3-4).
  Fact 0.27: Spencer the Painter is played by Rodd Christensen.
  Fact 0.28: Spencer the Painter's job is painter and musician.
  Fact 0.29: Spencer the Painter's house is the Orange house.
  Fact 0.30: Spencer the Painter's song is Climbing Up My Musical Ladder (Series 1-4).
  Fact 0.31: Spencer the Painter's song is If You Need a Little Rhythm (Series 3-4).
  Fact 0.32: Suzie Sweet is played by Mary Riggans.
  Fact 0.33: Suzie Sweet's job is shop and café worker.
  Fact 0.34: Suzie Sweet's house is the Red shop.
  Fact 0.35: Suzie Sweet's song is I'm Suzie Sweet, I'm Penny Pocket (Series 1-4).
  Fact 0.36: Suzie Sweet's song is Suzie's Cooking (Series 3-4).
  Fact 0.37: Penny Pocket is played by Kim Tserkezie.
  Fact 0.38: Penny Pocket's song is I'm Suzie Sweet, I'm Penny Pocket (Series 1-4).
  Fact 0.39: Penny Pocket's song is Sort It (Series 3-4).

Retrieved items:
<item 1>
Balamory
Edie McCredie drives the nursery school bus . She has travelled all over the world , and has a variety of photographs and souvenirs to talk about . She is also
an expert driver and motor mechanic , and occasionally gets exasperated with other road users . Police officer PC Plum aspires to be a master detective , but
Balamory is a crime free village . He spends most of his time watching wildlife and using his detective skills , to figure out what the animals have been doing
. He is also particularly interested in rules , regulations , and safety . Spencer is officially responsible for painting the coloured houses of Balamory , but
also paints pictures and creates music . His painter 's ladder is musical , each rung sounding a different note . Spencer is also the only American to reside in
Balamory and he is black . Suzie Sweet and Penny Pocket together run the village shop and cafe . Suzie Sweet is an older , grandmotherly figure who loves to
tell customers about the items in the shop . Penny Pocket is a young woman who uses a wheelchair ; she has a talent for mathematics .
</item 1>

<item 2>
Balamory
External links ( edit ) http://www.bbc.co.uk/cbeebies/shows/balamory Press release at the launch of Balamory ) at bbc.co.uk
http://www.bbc.co.uk/pressoffice/pressreleases/stories/2002/08_august/30/balamory.shtml CBeebies - Balamory ) at bbc.co.uk Balamory on IMDb Balamory at TV.com
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Balamory&oldid=807129679 '' Categories : Balamory BBC children 's television programmes Fictional
populated places in Scotland 2002 British television programme debuts 2005 British television programme endings 2000s Scottish television series Musical
television series Preschool education television series Television shows set in Scotland Isle of Mull 2002 establishments in Scotland BBC Scotland television
programmes 2000s British children 's television series Hidden categories : Use dmy dates from March 2014 Articles needing additional references from December
2010 All articles needing additional references Talk Contents About Wikipedia Dansk Polski Edit links This page was last edited on 26 October 2017 , at 02 : 40
.
</item 2>

<item 3>
Balamory
I 'm Penny Pocket ( Series 1 -- 4 ) Suzie 's Cooking ( Series 3 -- 4 ) Penny Pocket Kim Tserkezie I 'm Suzie Sweet , I 'm Penny Pocket ( Series 1 -- 4 ) Sort It
( Series 3 -- 4 ) The nursery teacher Miss Hoolie is the framing character and narrator for each episode . She introduces the programme and the problem which
needs to be solved , provides a recap in the middle , and summarises the story at the end of the episode . Archie the Inventor builds zany creations from
household objects , such as boxes , bottles , yoghurt pots , string , and similar items that young children might typically use in craft projects . His
inventions are intended to be useful , but sometimes backfire . Josie Jump is the fitness instructor at the primary school next door to Miss Hoolie 's nursery
school . She plays and coaches all types of gymnastics , sports , and dance , and encourages the young viewers to exercise . She is also talented at
storytelling through expressive movement and dance . Edie McCredie drives the nursery school bus .
</item 3>

<item 4>
Balamory
BAFTA . Retrieved 13 January 2010 . Jump up ^ `` Past Winners and Nominees - Children 's - Awards - 2005 '' . BAFTA . Archived from the original on 23 February
2010 . Retrieved 13 January 2010 .
</item 4>

<item 5>
Balamory
Each character also has one or more individual songs . Character Actor Job House Song ( s ) Miss Hoolie Julie Wilson Nimmo Nursery teacher Green house Nursery
Song : Everybody everyone Day off song : What do you want to do today ( Series 1 -- 2 ) Strike up the band ( Series 3 -- 4 ) Archie the Inventor Miles Jupp
Inventor Pink castle I 'm Archie the Inventor ( Series 1 - 4 ) Great Inventions ,
</item 5>

<item 6>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 6>

<item 7>
Balamory
This episode also featured Greg Hemphill ( Julie Wilson Nimmo 's husband in real life ) and John Altman , who plays Nick Cotton in the BBC soap opera EastEnders
. Celebrity chef Keith Floyd appeared in Suzie Sweet 's song `` Suzie 's Cookin ' '' . Occasionally , the shots of children entering the nursery are cut down
for repeats for time reasons . Retirement ( edit ) On 30 April 2005 , the BBC announced that it would not order another season of the series , citing they
wanted to experiment and create more new programme ideas . In that year , all the cast ( except for two of them ) performed a farewell touring show called ``
Balamory Live : Strike up the Band '' , a follow up to the `` Balamory Live : What 's The Story '' tour from 2004 . By the time the programme was retired , many
of the cast were also keen to move on . Miles Jupp , who played Archie , stated that his role caused some problems when he was performing stand up on the
Edinburgh Fringe , due to parents assuming his show was child friendly , and bringing their children to see it .
</item 7>

<item 8>
Balamory
28 -- 30 minutes . Specials Production company ( s ) BBC Scotland Distributor BBC Release Original network CBeebies Picture format 16 : 9 Widescreen Audio
format Stereo Original release 10 February 2002 -- 14 April 2005 External links Website www.bbc.co.uk/cbeebies/shows/balamory Balamory is a Scottish live action
television series on British television ( BBC One , BBC Two and CBeebies ) for pre school children , about a fictional small island community called Balamory in
Scotland . It was produced between 10 February 2002 and 14 April 2005 by BBC Scotland , with 254 episodes made ( including a DVD exclusive Christmas episode ) .
The series was created by Brian Jameson . Balamory was filmed mostly in Tobermory on the Isle of Mull , with the exception of scenes at Archie 's castle filmed
at Fenton Tower in North Berwick , and other scenes , such as Camden and the nursery filmed in Glasgow . A select series of episodes was shown for two brief
seasons in the United States on the Discovery Kids channel . It was also shown on TLC .
</item 8>

<item 9>
Lynne Hobbs
Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie McFarlane Poppy Meadow Darren Miller Demi Miller Keith Miller Mickey Miller Rosie Miller Rob Minter
Archie Mitchell Ben Mitchell Danny Mitchell Glenda Mitchell Grant Mitchell Jamie Mitchell Kate Mitchell Little Mo Mitchell Peggy Mitchell Ronnie Mitchell Roxy
Mitchell Sam Mitchell Tiffany Mitchell Vinnie Monks Alfie Moon Anthony Moon Danny Moon Eddie Moon Jake Moon Michael Moon Nana Moon Spencer Moon Tyler Moon
Trevor Morgan Rod Norman Andy O'Brien Mercy Olubunmi Ali Osman Mehmet Osman Sue Osman Steve Owen Annie Palmer George Palmer Lola Pearce Minty Peterson Frankie
Pierre Paul Priestly Irene Raymond Louise Raymond Simon Raymond Terry Raymond Dennis Rickman Binnie Roberts Roly Willy Roper Matthew Rose Colin Russell Mandy
Salter Trevor Short Lydia Simmonds Ethel Skinner Charlie Slater Sean Slater Zoe Slater Leon Small Babe Smith Gus Smith Mary Smith Dan Sullivan Gavin Sullivan
Dawn Swann Celestine and Etta Tavernier Clyde Tavernier Hattie Tavernier Jules Tavernier Kelly Taylor Heather Trott Anthony Trueman Paul Trueman Yolande Trueman
Owen Turner Angie Watts Chrissie Watts Den Watts Wellard Carl White Carly Wicks David Wicks Dean Wicks Joe
</item 9>

<item 10>
The Durrells
The series is written by Simon Nye , directed by Steve Barron and Roger Goldby , and produced by Christopher Hall . The executive producers are Lee Morris and
Sally Woodward Gentle. Lee Durrell , Gerald Durrell 's widow and director of the Durrell Wildlife Conservation Trust , acted as consultant . The series is
partly filmed on Corfu and at Ealing Studios in London . Contents ( hide ) 1 Story 2 Characters 3 Series overview 4 Episodes 4.1 Series 1 ( 2016 ) 4.2 Series 2
( 2017 ) 4.3 Series 3 ( 2018 ) 5 Reception 6 Broadcast 7 See also 8 References 9 External links Story ( edit ) The series begins in 1935 , when Louisa Durrell
suddenly announces that she and her four children will move from Bournemouth to the Greek island of Corfu . Her husband has died some years earlier and the
family is experiencing financial problems . A Homeric battle ensues as the family adapts to life on the island which , despite a lack of electricity , is cheap
and an earthly paradise .
</item 10>

<item 11>
Balamory
Groovy Solutions ( Series 3 -- 4 ) Josie Jump Buki Akib ( series 1 - 2 ) Kasia Haddad ( Series 3 -- 4 ) Fitness instructor Yellow house Josie Jump is My Name (
Jump a Little Higher ) ( Series 1 - 4 ) Cheer You Up ( Series 3 -- 4 ) Edie McCredie Juliet Cadzow Bus driver Blue garage / house When I Honk My Horn ( Series 1
- 4 ) Let Me Take You on a Journey ( Series 3 -- 4 ) PC Plum Andrew Agnew Policeman Black and white police station I 'm PC Plum ( Series 1 -- 4 ) Follow the
Clue ( Series 3 -- 4 ) Spencer the Painter Rodd Christensen Painter / Musician Orange house Climbing Up My Musical Ladder ( Series 1 -- 4 ) If You Need a Little
Rhythm ( Series 3 -- 4 ) Suzie Sweet Mary Riggans Shop and café workers Red shop I 'm Suzie Sweet ,
</item 11>

<item 12>
Balamory
It was also shown on TLC . In Ireland , episodes were shown until recently on weekdays on RTÉ Two 's The Den and continue to be shown on The Den 's replacement
, RTÉjr . Tobermory , Mull , the setting for the fictional town of Balamory Edie McCredie 's bus ( LDV Convoy ) in the Glasgow Museum of Transport Contents (
hide ) 1 Characters 2 Episodes 2.1 Episode guide 3 Audience 4 Songs 5 Production 6 Retirement 7 Awards 8 References 9 External links Characters ( edit ) There
are eight central characters in Balamory . Each character wears a distinctive colour of clothing like pink or yellow , and lives in a house of the same colour
like Archie lives in a pink castle , with the exception of Penny Pocket ( who shares the red house / shop with Suzie Sweet , and wears blue ) and PC Plum ( who
lives in the white house but wears a police uniform ) . Each character also has one or more individual songs .
</item 12>

<item 13>
Balamory
Penny Pocket is a young woman who uses a wheelchair ; she has a talent for mathematics . Episodes ( edit ) A typical episode follows this general plan : The
opening credits show the town of `` Balamory '' with its brightly coloured houses . Miss Hoolie opens the nursery school , greets the nursery children , and
talks about that day 's weather . One of the other characters ( who will be the main character of that episode ) tells Miss Hoolie about a problem . This
character then sings `` Which Coloured House Are We Going To ? '' , asking the young viewers to guess which of the Balamory characters will be most helpful in
solving the problem . The main character then proceeds to visit several other characters until the problem is solved . Miss Hoolie and the main character
provide a summary of the story at each point , and a final recap at the end of the episode . For example , in one episode Josie Jump has been asked to look
after a neighbour 's rabbit , but does not know what it needs . She is advised to visit PC Plum , who advises her to feed it vegetables .
</item 13>

<item 14>
Balamory
The storyline revolves around simple problems designed to challenge pre schoolers ' minds . Songs ( edit ) There are many songs in Balamory , mainly sung by the
actors . These songs are used consistently throughout the series , when corresponding characters or circumstances are introduced . In the run starting from
September 2004 , new songs were introduced . These songs are longer and take up more time in the episode , so the old versions were still often used . In
addition to the character specific songs mentioned in the `` Characters '' section , there are two general songs : `` What 's the Story in Balamory ? '' is the
show 's theme song , sung over the opening titles and played as an instrumental over the closing credits . `` Which Coloured House Are We Going To ? '' is sung
by the main character of each episode after introducing that episode 's problem . Production ( edit ) Very few episodes feature actors other than the main
characters and the nursery children . Terry Wogan made a guest appearance in one episode ( The Game Show ) as a television director .
</item 14>

<item 15>
The Durrells
However , the appeal becomes ever distant to see upon their arrival . An austere life involves her attempting to withstand her three sons ' and daughter 's lack
of regard for anything other than their own interests , with Gerry befriending an animal lover and forming an exponentially growing menagerie ; Leslie 's
penchant for using firearms , until an incident compels him to give it up and search for love ; Margo discovering the local community 's less - than -
favourable attitudes toward women ; and Larry 's attempts to quell his mother proving this beyond a doubt ; all begins with a welcoming local man , Spiros ,
whose unintentional gift of a housemaid is somewhat fleetingly relieving for Louisa , until her children inevitably get in the way .
</item 15>

<item 16>
The Durrells
8 `` Episode 2 '' Steve Barron Simon Nye 30 April 2017 ( 2017 - 04 - 30 ) 6.61 After Gerry goes missing , Louisa feels she has become too complacent in her
parenting and has let her family down , particularly Larry , who is feeling downcast at the lack of response following the publication of his novel . While she
attempts to drum up support for Larry 's novel by disemminating leaflets for a reading , she resolves to give Gerry a proper education by hiring Spiros as a
tutor , who transpires to be more stringent in teaching as she thought . However , the book reading draws a marginal crowd , and Larry chides his mother for the
failure , and her generally lacklustre parenting , both before and after he receives mail praising his novel ; as a result of this and Gerry 's magpies stealing
pages of his next novel 's manuscript , Larry makes the decision to leave home .
</item 16>

<item 17>
Balamory
Balamory - wikipedia Balamory Jump to : navigation , search This article needs additional citations for verification . Please help improve this article by
adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2010 ) ( Learn how and when to remove this template message
) Balamory Created by Brian Jameson Starring Julie Wilson Nimmo Miles Jupp Kasia Haddad Buki Akib Juliet Cadzow Andrew Agnew Rodd Christensen Mary Riggans Kim
Tserkezie Country of origin United Kingdom Original language ( s ) English No. of episodes 254 , including Christmas special . Production Producer ( s ) Brian
Jameson Running time 19 -- 21 minutes . 28 -- 30 minutes .
</item 17>

<item 18>
Balamory
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 18>

<item 19>
Balamory
Julie Wilson Nimmo , who played Miss Hoolie , complained that she could not take her children to the local play area without being mobbed . Awards ( edit )
Nominated for Best Pre-school Live Action Series at the 2003 BAFTA Children 's Awards . Awarded Best Pre-school Live Action Series at the 2004 BAFTA Children 's
Awards . Nominated for Best Pre-school Live Action Series at the 2005 BAFTA Children 's Awards . References ( edit ) Jump up ^ The Sunday Herald talks to the
Balamory cast and production team Jump up ^ Ross , Peter ( 8 December 2004 ) . `` What 's the story ? '' . The Guardian . Retrieved 19 July 2017 . Jump up ^ ``
Past Winners and Nominees - Children 's -- Awards - 2003 '' . BAFTA . Retrieved 13 January 2010 . Jump up ^ `` Past Winners and Nominees - Children 's - Awards
- 2004 '' . BAFTA . Retrieved 13 January 2010 .
</item 19>

<item 20>
Balamory
She is advised to visit PC Plum , who advises her to feed it vegetables . She then goes to the shop run by Pocket and Sweet to buy rabbit food , and finally
brings the rabbit to Miss Hoolie 's nursery for the children to feed and pat it . Each episode of Balamory contains at least five songs : `` What 's the Story
in Balamory ? '' , the theme song Miss Hoolie 's opening song , either `` Everybody , Everyone '' if the nursery school is open , or one of the two `` day off
'' songs otherwise `` Which Coloured House Are We Going To ? '' , sung by the main character after presenting his or her problem Character - specific songs ,
sung by the characters visited by the main character Episode guide ( edit ) Series One Series Two Series Three Series Four Audience ( edit ) The programme was
aimed at pre schoolers . The programme 's creator had intended it as a `` soap opera for children '' . The show can also be seen in a humorous light . The
characters in Balamory are somewhat naive and light hearted , often appearing to be children trapped in adult bodies with adult roles .
</item 20>
=== END ITEM id=bf1dc89b3bca40ff ===

=== ITEM id=8b299da75e78f8d3 ===
Gold sentences and facts:
Sentence 0: In the 12th century , luxury increased and bedsteads were made of wood much decorated with inlaid , carved , and painted ornamentation . They also used folding beds , which served as couches by day and had cushions covered with silk laid upon leather . At night a linen sheet was spread and pillows placed , while silk - covered skins served as coverlets . The Carolingian manuscripts show metal bedsteads much higher at the head than at the feet , and this shape continued in use until the 13th century in France , many cushions being added to raise the body to a sloping position . In 12th - century manuscripts , the bedsteads appear much richer , with inlays , carving , and painting , and with embroidered coverlets and mattresses in harmony . Curtains were hung above the bed and a small hanging lamp is often shown .
  Fact 0.0: In the 12th century, luxury increased.
  Fact 0.1: In the 12th century, bedsteads were made of wood.
  Fact 0.2: The wooden bedsteads were much decorated with inlaid, carved, and painted ornamentation.
  Fact 0.3: Folding beds were used.
  Fact 0.4: The folding beds served as couches by day.
  Fact 0.5: The folding beds had cushions covered with silk laid upon leather.
  Fact 0.6: At night a linen sheet was spread on the bed.
  Fact 0.7: At night pillows were placed on the bed.
  Fact 0.8: At night silk-covered skins served as coverlets.
  Fact 0.9: Carolingian manuscripts show metal bedsteads much higher at the head than at the feet.
  Fact 0.10: The shape of the metal bedsteads with a higher head continued in use until the 13th century in France.
  Fact 0.11: Many cushions were added to raise the body to a sloping position.
  Fact 0.12: In 12th-century manuscripts, bedsteads appear much richer.
  Fact 0.13: The richer 12th-century bedsteads have inlays, carving, and painting.
  Fact 0.14: The richer 12th-century bedsteads have embroidered coverlets and mattresses in harmony.
  Fact 0.15: Curtains were hung above the bed.
  Fact 0.16: A small hanging lamp is often shown.

Retrieved items:
<item 1>
Bed
Wikimedia Commons has media related to Beds . Bedding Bed types ( Bed sizes ) Banig Bassinet Box - bed Bunk bed Cage bed Camp bed Canopy bed Couch bed Cradle (
bed ) Daybed Four - poster bed Futon Hammock Hospital bed Infant bed Kang bed - stove Lit a la turque Loft bed Charpai Murphy bed Petate Platform bed Sleigh bed
Sofa bed Toddler bed Trundle bed Bed components Bed frame Bed sheet Bed skirt Cot side Footboard Headboard Mattresses Air mattress Featherbed Mattress pad
Mattress protector Memory foam Orthopedic mattress Waterbed Bed bases Box - spring Bunkie board Blankets Afghan Comforter Duvet Duvet cover Electric blanket
Hudson 's Bay point blanket Patchwork quilt Photo blanket Quilt Razai Security blanket Silk comforter Sleeping bag Pillows Acupressure pillow Bamboo wife
Bolster Contour leg pillow Cushion Dakimakura Eye pillow Orthopedic pillow Phonetic pillow Sex pillow Speaker pillow Throw pillow Related items Bed warmer Couch
Nightstand Psychophysiology : Sleep and sleep disorders ( F51 and G47 / 307.4 and 327 ) Sleep stages Rapid eye movement ( REM ) Non-rapid eye movement Slow -
wave Brain waves Alpha wave Beta wave Delta
</item 1>

<item 2>
Bed
Jump up ^ `` TCTerms - Standard - double vs. Standard - twin ( English ) '' . www.translatorscafe.com . Retrieved 2017 - 10 - 31 . Jump up ^ `` Even Beds Go
King - Size '' Popular Mechanics , December 1954 , p. 128 , bottom of page . Jump up ^ `` The Golden Bed '' . Victoria and Albert Museum . Retrieved 26 May 2013
. Jump up ^ Independent . `` India 's royal riches : The maharajas ' opulent lifestyle '' . Retrieved 31 July 2017 . Jump up ^ Brooklyn Museum . `` Decorative
Arts : Convertible Bed in Form of Upright Piano '' . Retrieved 11 March 2012 . Jump up ^ ( in English ) `` Bed ( Lit à la Polonaise ) '' . getty.edu . Archived
from the original on 1 March 2009 . Retrieved 26 January 2009 . Jump up ^ `` Captain 's bed '' . Dictionary.com . Retrieved 26 May 2012 .
</item 2>

<item 3>
Bed
During the 17th century this curious custom became general , perhaps to avoid the tiresome details of etiquette . Portable beds were used in high society in
France till the end of the Ancien Régime . The earliest of which mention has been found belonged to Charles the Bold . They had curtains over a light framework
, and were in their way as fine as the stationary beds . Iron beds appear in the 18th century ; the advertisements declare them as free from the insects which
sometimes infested wooden bedsteads . Elsewhere , there was also the closed bed with sliding or folding shutters , and in England -- where beds were commonly
quite simple in form -- the four poster was the usual citizen 's bed until the middle of the 19th century . Bed sizes Main article : Bed size Bed sizes vary
considerably around the world , with most countries having their own standards and terminology . While the `` double '' size appears to be standard among
English speaking countries , based on the imperial measurement of 4 ft 6 in by 6 ft 3 in ( 137 cm x 190 cm ) , the sizes for other bed types tend to vary .
</item 3>

<item 4>
Bed
A futon is a traditional style of Japanese bed using a mattress on a wooden frame . Futons are also available in a larger Western style which can fold halfway
for sitting . Futons were traditionally made with cotton , but in the 2000s , many futons include synthetic foam . A four poster bed is a bed with four posts ,
one in each corner , that support a tester . A hammock is a piece of suspended fabric or netting , used on ships and in some homes . A hideaway bed , invented
by Sarah E. Goode in response to the needs of apartment - dwellers , folds up into another piece of furniture , such as a shelf or desk , when not in use . A
hospital bed is specifically designed to facilitate convalescence , traditionally in a hospital or nursing facility , but increasingly in other settings , such
as a private residence . Hospital beds are typically adjustable , so that the head or feet can be raised or lowered . Modern hospital beds commonly have wheels
to assist in moderate relocation , but they are larger and generally more permanently placed than a trolley ( US : gurney ) .
</item 4>

<item 5>
Bed
Silk , velvet , and even cloth of gold were frequently used . Inventories from the beginning of the 14th century give details of these hangings lined with fur
and richly embroidered . It was then that the Four poster bed ( also known as a tester bed ) made its first appearance , the bed being slung from the ceiling or
fastened to the walls , a form which developed later into a room within a room , shut in by double curtains , sometimes even to exclude all drafts . The space
between bed and wall was called the ruelle , and very intimate friends were received there . The 14th century is also the time when feather beds became highly
prized possessions . In the 15th century beds became very large , reaching 7 to 8 feet ( 2.1 to 2.4 m ) by 6 to 7 feet ( 1.8 to 2.1 m ) . The mattresses were
often filled with pea - shucks , straw , or feathers .
</item 5>

<item 6>
Bed
Ancient Romans had various kinds of beds for repose . These included : lectus cubicularis , or chamber bed , for normal sleeping lectus genialis , the marriage
bed , it was much decorated , and was placed in the atrium opposite the door lectus discubitorius , or table bed , on which they ate -- for they ate while lying
on their left sides -- there usually being three people to one bed , with the middle place accounted the most honorable position lectus lucubratorius , for
studying and a lectus funebris , or emortualis , on which the dead were carried to the pyre Medieval Europe The ancient Germans lay on the floor on beds of
leaves covered with skins , or in a kind of shallow chest filled with leaves and moss . In the early Middle Ages they laid carpets on the floor or on a bench
against the wall , placed upon them mattresses stuffed with feathers , wool , or hair , and used skins as a covering . Curtains were hung from the ceiling or
from an iron arm projecting from the wall . They appear to have generally lain naked in bed , wrapping themselves in large linen sheets which were stretched
over the cushions .
</item 6>

<item 7>
Bed
Roman mattresses were stuffed with reeds , hay , or wool . Feathers were used towards the end of the Republic , when custom demanded luxury . Small cushions
were placed at the head and sometimes at the back . The bedsteads were high and could only be ascended by the help of steps . They were often arranged for two
people , and had a board or railing at the back , as well as the raised portion at the head . The counterpanes were sometimes very costly , generally purple
embroidered with figures in gold ; and rich hangings fell to the ground masking the front . The bedsteads themselves were often of bronze inlaid with silver ,
and Elagabalus had one of solid silver . In the walls of some houses at Pompeii bed niches are found which were probably closed by curtains or sliding
partitions . Ancient Romans had various kinds of beds for repose .
</item 7>

<item 8>
Bed
Most often , the difference is 2 - 5 inches . Notable examples The Great Bed of Ware , one of the largest beds in the world One of the largest beds in the world
is the Great Bed of Ware , made in about 1580 . It is 3.26 metres ( 10.7 ft ) wide , 3.38 metres ( 11.1 ft ) long . The bed is mentioned by Shakespeare in
Twelfth Night . It is now in the Victoria and Albert Museum ( V&A ) in London . Another bed in the V&A is the Golden Bed created by William Burges in 1879 . In
1882 , an Indian Maharajah had a bed made of solid silver . At each corner of the bed there was a life - sized statue of a naked woman holding a fan . When the
Maharajah lay on the bed , his weight started a mechanism that made the women wave their fans . In 1865 , a convertible bed in the form of an upright piano was
available , which could provide home entertainment while saving space . Types This section does not cite any sources . Please help improve this section by
adding citations to reliable sources .
</item 8>

<item 9>
Bed
Some inexpensive hostels provide bunk beds for guests . Bunk beds are used for children in private homes . A loft bed is similar to a bunk bed , except there is
no lower bunk . This leaves space underneath for storage , other furniture , a desk etc . A captain 's bed ( also known as a `` captain bed '' , `` chest bed ''
, or `` cabin bed '' ) is a platform bed with drawers and storage compartments built in underneath . A camp bed ( also `` cot '' ) is a simple , temporary ,
portable bed used by armies and by campers . Cots are also used to provide a sleeping surface for refugees and other homeless people during disasters , floods ,
or other crises . A canopy bed is similar to a four poster bed , but the posts usually extend higher and are adorned or draped with cloth , sometimes completely
enclosing the bed . A curtained bed is a luxury bed with curtains . A daybed is a couch that is used as a seat by day and as a bed by night . Usually it has pop
up trundle which is used as bed in the night . A futon is a traditional style of Japanese bed using a mattress on a wooden frame .
</item 9>

<item 10>
Bed
The `` hospital bed '' is also a common unit of measurement for the capacity of any type of inpatient medical facility , though it is just as common to shorten
the term to `` bed '' in that usage ( e.g. The hospital has 250 beds ... ) . An infant bed ( also `` crib '' or `` cot '' ) is a small bed specifically for
babies and infants . An iron bed , developed in the 1850s , is constructed of iron and steel . A kang bed - stove is a Chinese ceramic room heater used as the
platform for a bed . A Manjaa is a traditional Punjabi bed made of tied ropes bordered by a wooden frame . A mourning bed ( `` illustration '' ) is a formal
canopied bed , with the deceased , a wax effigy , or symbols of rank A Murphy bed or wallbed is a bed that can fold up into a wall or cabinet to save space . An
Ottoman bed ( in the UK ) is a type of storage bed in which the storage area is placed underneath the mattress base and accessed by lifting the hinged mattress
frame with the help of a spring or hydraulic mechanism . A pallet is a thin , lightweight mattress .
</item 10>

<item 11>
Bed
Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( April 2015 ) ( Learn how and
when to remove this template message ) See also : Category : Beds Lit à la Polonaise ( Polish style bed ) , Royal Castle in Warsaw , 18th century . Patent #
322,177 , on 14 July 1885 issued to Sarah E. Goode for a cabinet bed Drawing of a candle - lit mourning bed ( Trauergerüst ) for abbess Franziska Christine von
Pfalz - Sulzbach , 1776 Chinese style beds There are many varieties of beds : An adjustable bed is a bed that can be adjusted to a number of different positions
. Most hospital beds are adjustable , so that a patient can have different parts of her body elevated for medical reasons . Some people have adjustable beds in
private homes . Some adjustable beds are designed for couples ; they use two separate mattresses and adjustment mechanisms . This permits one partner to be
lying flat to sleep while the other has the head and shoulders elevated to watch television or read .
</item 11>

<item 12>
Bed
A similar bed can be seen at the St Fagans National History Museum in Wales . Odysseus also gives an account of how he crafted the nuptial bed for himself and
Penelope , out of an ancient , huge olive tree trunk that used to grow on the spot before the bridal chamber was built . His detailed description finally
persuades the doubting Penelope that the shipwrecked , aged man is indeed her long - lost husband . Homer also mentions the inlaying of the woodwork of beds
with gold , silver , and ivory . The Greek bed had a wooden frame , with a board at the head and bands of hide laced across , upon which skins were placed . At
a later period the bedstead was often veneered with expensive woods ; sometimes it was of solid ivory veneered with tortoise - shell and with silver feet ;
often it was of bronze . The pillows and coverings also became more costly and beautiful ; the most celebrated places for their manufacture were Miletus ,
Corinth and Carthage . Folding beds , too , appear in the famous Ancient Greek vase paintings . Roman mattresses were stuffed with reeds , hay , or wool .
</item 12>

<item 13>
Bed
( 2011 ) . Middle Stone Age Bedding Construction and Settlement Patterns at Sibudu , South Africa . Science 9 December 2011 : Vol. 334 no . 6061 pp. 1388 - 1391
Jump up ^ `` Skara Brae -- The Furniture '' . orkneyjar.com . Jump up ^ `` Headrest with Two Images of the God Bes '' . Retrieved 8 July 2014 . Jump up ^ ``
Definition of CHARPOY '' . Retrieved 30 December 2016 . Jump up ^ This article incorporates text from a publication now in the public domain : Chambers ,
Ephraim , ed. ( 1728 ) . `` `` . Cyclopædia , or an Universal Dictionary of Arts and Sciences ( first ed . ) . James and John Knapton , et al. `` BED '' .
History of Science and Technology . ^ Jump up to : `` Medieval Furniture & Home Decor '' . furniturestyles.net . Retrieved 26 November 2010 . Jump up ^ ``
TCTerms - Standard - double vs.
</item 13>

<item 14>
Bed
Contents ( hide ) 1 History 1.1 Ancient world 1.2 Medieval Europe 1.3 Renaissance and modern Europe 2 Bed sizes 3 Notable examples 4 Types 5 Frames 6 See also 7
References 8 External links History Ancient world Tutankhamun 's gilded bed from the 14th century BC Early beds were little more than piles of straw or some
other natural material ( e.g. a heap of palm leaves , animal skins , or dried bracken ) . An important change was raising them off the ground , to avoid drafts
, dirt , and pests . Bedding dated around to 3600 BC was discovered in Sibudu Cave , South Africa . The bedding consists of sedge and other monocotyledons
topped with the leaves of Cryptocarya woodii Engl . Beds found in a preserved northern Scottish village , which were raised boxes made of stone and likely
topped with comfortable fillers , were dated to between 3200 BC and 2200 BC . The Egyptians had high bedsteads which were ascended by steps , with bolsters or
pillows , and curtains to hang around .
</item 14>

<item 15>
Bed
So much gold was used that the velvet scarcely showed . Napoleon I 's bed In the 18th century feather pillows were first used as coverings in Germany , which in
the fashions of the bed and the curious etiquette connected with the bedchamber followed France for the most part . The beds were a la duchesse , but in France
itself there was great variety both of name and shape . The custom of the `` bed of justice '' upon which the king of France reclined when he was present in
parliament , the princes being seated , the great officials standing , and the lesser officials kneeling , was held to denote the royal power even more than the
throne . Louis XI is credited with its first use and the custom lasted till the end of the monarchy . In the chambre de parade , where the ceremonial bed was
placed , certain persons , such as ambassadors or great lords , whom it was desired to honour , were received in a more intimate fashion than the crowd of
courtiers . At Versailles women received their friends in their beds , both before and after childbirth , during periods of mourning , and even directly after
marriage -- in fact in any circumstances which were thought deserving of congratulation or condolence .
</item 15>

<item 16>
Bed
Dictionary.com . Retrieved 26 May 2012 . Jump up ^ `` Historical Guide : Bed Hardware '' . whitechapel-ltd.com . Archived from the original on 2006 - 03 - 12 .
Jump up ^ `` Bed Rail Fastener Options '' . home-improvement-and-financing.com . Jump up ^ `` Picture '' . srbworld.com . Archived from the original on 16 July
2011 . Retrieved 26 November 2010 . External links Wikiquote has quotations related to : Beds Look up bed in Wiktionary , the free dictionary . Wikimedia
Commons has media related to Beds .
</item 16>

<item 17>
Bed
The mattresses were often filled with pea - shucks , straw , or feathers . At this time great personages were in the habit of carrying most of their property
about with them , including beds and bed - hangings , and for this reason the bedsteads were for the most part mere frameworks to be covered up ; but about the
beginning of the 16th century bedsteads were made lighter and more decorative , since the lords remained in the same place for longer periods . Renaissance and
modern Europe In the 17th century , which has been called `` the century of magnificent beds '' , the style a la duchesse , with tester and curtains only at the
head , replaced the more enclosed beds in France , though they lasted much longer in England . Louis XIV had an enormous number of sumptuous beds , as many as
413 being described in the inventories of his palaces . Some of them had embroideries enriched with pearls , and figures on a silver or golden ground . The
great bed at Versailles had crimson velvet curtains on which `` The Triumph of Venus '' was embroidered . So much gold was used that the velvet scarcely showed
.
</item 17>

<item 18>
Bed
Southampton Medieval Merchant 's House bedroom In the 12th century , luxury increased and bedsteads were made of wood much decorated with inlaid , carved , and
painted ornamentation . They also used folding beds , which served as couches by day and had cushions covered with silk laid upon leather . At night a linen
sheet was spread and pillows placed , while silk - covered skins served as coverlets . The Carolingian manuscripts show metal bedsteads much higher at the head
than at the feet , and this shape continued in use until the 13th century in France , many cushions being added to raise the body to a sloping position . In
12th - century manuscripts , the bedsteads appear much richer , with inlays , carving , and painting , and with embroidered coverlets and mattresses in harmony
. Curtains were hung above the bed and a small hanging lamp is often shown . In the 14th century the woodwork became of less importance , generally being
entirely covered by hangings of rich materials . Silk , velvet , and even cloth of gold were frequently used .
</item 18>

<item 19>
Bed
Bed - wikipedia Bed This is the latest accepted revision , reviewed on 10 January 2018 . Jump to : navigation , search For other uses , see Bed ( disambiguation
) . Bedroom on the Detmold Open - air Museum premises A bed is a piece of furniture which is used as a place to sleep or relax . Most modern beds consist of a
soft , cushioned mattress on a bed frame , the mattress resting either on a solid base , often wood slats , or a sprung base . Many beds include a box spring
inner - sprung base , which is a large mattress - sized box containing wood and springs that provide additional support and suspension for the mattress . Beds
are available in many sizes , ranging from infant - sized bassinets and cribs , to small beds for a single person or adult , to large queen and king - size beds
designed for two people . While most beds are single mattresses on a fixed frame , there are other varieties , such as the murphy bed , which folds into a wall
, the sofa bed , which folds out of a sofa , and the bunk bed , which provides two mattresses on two tiers .
</item 19>

<item 20>
Bed
Couple adjustable beds also permit partners with different medical conditions to select a mattress positioning that best suits them . An air bed uses an air -
inflated mattress , sometimes connected to an electric air pump and having variable , firmness controls . The portable version of an air bed can also be rolled
up and packed ; so is meant for travel or temporary guest use . A bassinet is a bed specifically for newborns . A box - bed is a bed having the form of a large
box with wooden roof , sides , and ends , opening in front with two sliding panels or shutters ; often used in cottages in Scotland : sometimes also applied to
a bed arranged to fold up into a box . A brass bed has a frame constructed from brass . A brass - plated bed is a cheaper bed of iron with a thin covering of
brass , which with time peels off and the iron is exposed . A bunk bed is two or more beds one atop the other . Bunk beds are used for adults in military
barracks and in some ski lodges . Bunk beds are used for children and teens in summer camps . Some inexpensive hostels provide bunk beds for guests .
</item 20>
=== END ITEM id=8b299da75e78f8d3 ===
