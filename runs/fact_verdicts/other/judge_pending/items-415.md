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

This file has 4 items.

=== ITEM id=3a809b20cec8efe5 ===
Gold sentences and facts:
Sentence 0: The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.
  Fact 0.0: The Battle of Okinawa is also known as 沖縄戦 (Okinawa-sen in Hepburn romanization) and as 'Uchinaa ikusa' in Okinawan.
  Fact 0.1: The Battle of Okinawa was codenamed Operation Iceberg.
  Fact 0.2: The Battle of Okinawa was a major battle of the Pacific War.
  Fact 0.3: The Battle of Okinawa was fought on the island of Okinawa.
  Fact 0.4: The Battle of Okinawa was fought by United States Marine and Army forces against the Imperial Japanese Army.
  Fact 0.5: The Battle of Okinawa included the largest amphibious assault in the Pacific War during World War II.
  Fact 0.6: The largest amphibious assault in the Pacific War was the April 1, 1945 invasion of Okinawa itself.
Sentence 1: Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.
  Fact 1.0: Operation Diadem was also referred to as the Fourth Battle of Monte Cassino.
  Fact 1.1: In Canada, Operation Diadem was called the Battle of the Liri Valley.
  Fact 1.2: Operation Diadem was an offensive operation undertaken by the Allies of World War II.
  Fact 1.3: The Allies in Operation Diadem included the U.S. Fifth Army.
  Fact 1.4: The Allies in Operation Diadem included the British Eighth Army.
  Fact 1.5: Operation Diadem took place in May 1944.
  Fact 1.6: Operation Diadem was part of the Italian Campaign of World War II.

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
Battle of Saipan
The Battle of Saipan was a battle of the Pacific campaign of World War II, fought on the island of Saipan in the Mariana Islands from 15 June to 9 July 1944.

 The Allied invasion fleet embarking the expeditionary forces left Pearl Harbor on 5 June 1944, the day before Operation Overlord in Europe was launched.

 The U.S. 2nd Marine Division, 4th Marine Division, and the Army's 27th Infantry Division, commanded by Lieutenant General Holland Smith, defeated the 43rd
Infantry Division of the Imperial Japanese Army, commanded by Lieutenant General Yoshitsugu Saito.
</item 2>

<item 3>
Battle of Attu
The Battle of Attu, which took place from 11–30 May 1943, was a battle fought between forces of the United States, aided by Canadian reconnaissance and
fighter-bomber support, and the Empire of Japan on Attu Island off the coast of the Territory of Alaska as part of the Aleutian Islands Campaign during the
American Theater and the Pacific Theater and was the only land battle of World War II fought on incorporated territory of the United States.

 It is also the only land battle in which Japanese and American forces fought in Arctic conditions.
</item 3>

<item 4>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 4>

<item 5>
World War II caused an estimated 50–80+ million deaths: 50–55 million civilians and 21–25 million military personnel. Major Pacific battles included Bataan
(1942; mass surrender and Death March), Attu (1943), Saipan (1944), Manila (1945; over 100,000 civilians killed), Guam (1941 defeat, 1944 recapture), and
Okinawa (1945; 82 days). Other conflicts covered include
</item 5>

<item 6>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 6>

<item 7>
Myron F. Diduryk
Myron F. Diduryk (July 15, 1938 to April 24, 1970) was a Ukrainian-American United States Army Major, who played a key role as an infantry company commander in
the Battle of Ia Drang, the first major battle of the Vietnam War.

 His exploits in that battle were described by Hal Moore in, "We Were Soldiers Once and Young".

 Moore said that Diduryk was, “… the finest battlefield company commander I had ever seen, bar none.”

 Diduryk was killed in action on his second tour in Vietnam.
</item 7>

<item 8>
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
</item 8>

<item 9>
Operation Diadem order of battle
Operation Diadem order of battle is a listing of the significant formations that were involved in the fighting on the Winter Line and at the Anzio bridgehead
south of Rome during "Operation Diadem" in May - June 1944 which resulted in the Allied breakthrough at Cassino and the breakout at Anzio leading to the capture
of Rome.
</item 9>

<item 10>
Battle of Guam (1941)
The First Battle of Guam was an engagement during the Pacific War in World War II, and took place from 8 December to 10 December 1941 on Guam in the Mariana
Islands between Japan and the United States.

 The American garrison was defeated by Japanese forces on 10 December, which resulted in an occupation until the Second Battle of Guam in 1944.
</item 10>

<item 11>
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
</item 11>

<item 12>
Operation Epsom
Operation Epsom, also known as the First Battle of the Odon, was a British Second World War offensive that took place between 26 and 30 June 1944, during the
Battle of Normandy.

 The offensive was intended to outflank and seize the German-occupied city of Caen, an important Allied objective, in the early stages of Operation Overlord,
the Allied invasion of north-west Europe.
</item 12>

<item 13>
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
</item 13>

<item 14>
Battle of Guam (1944)
The Second Battle of Guam (21 July – 10 August 1944) was the American recapture of the Japanese-held island of Guam, a U.S. territory in the Mariana Islands
captured by the Japanese from the U.S. in the 1941 First Battle of Guam during the Pacific campaign of World War II.
</item 14>

<item 15>
Operation Kikusui
Operation Kikusui (菊水作戦 , Kikusui sakusen ) was a series of suicidal air attacks by Imperial Japanese forces during the Battle of Okinawa against Allied fleets
in the waters around Okinawa, as part of Operation Ten-Go.

 The name of the operation, "Kikusui", comes from the hata-jirushi of the samurai Kusunoki Masashige.
</item 15>

<item 16>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 16>

<item 17>
The entries cover Allied operations across World War II and one ancient battle: the 1943 invasion of Italy (Salerno, Calabria, Taranto); Normandy’s 1944 Epsom
offensive and Gold Beach landings; the 21st Army Group’s campaign in northwest Europe; and the 1945 Allied advance into Germany and southern Germany. Other
events include Operation Barras’s 2000 rescue of British hostages in Sierra Leone, the deadly 1943 Naples post-office bombing
</item 17>

<item 18>
Allied invasion of Italy
The Allied invasion of Italy was the Allied amphibious landing on mainland Italy that took place on 3 September 1943 during the early stages of the Italian
Campaign of World War II.

 The operation was undertaken by General Sir Harold Alexander's 15th Army Group (comprising General Mark W. Clark and General Bernard Montgomery's British
Eighth Army) and followed the successful invasion of Sicily.

 The main invasion force landed around Salerno on 9 September on the western coast in Operation Avalanche, while two supporting operations took place in
Calabria (Operation Baytown) and Taranto (Operation Slapstick).
</item 18>

<item 19>
Battle of Okinawa
The Battle of Okinawa (Japanese: 沖縄戦 , Hepburn: Okinawa-sen ) (Okinawan: 沖縄戦 , "Uchinaa ikusa " ), codenamed Operation Iceberg, was a major battle of the
Pacific War fought on the island of Okinawa by United States Marine and Army forces against the Imperial Japanese Army and included the largest amphibious
assault in the Pacific War during World War II, the April 1, 1945, invasion of Okinawa itself.

 The 82-day battle lasted from April 1 until June 22, 1945.

 After a long campaign of island hopping, the Allies were planning to use Okinawa, a large island only 340 mi away from mainland Japan, as a base for air
operations for the planned invasion of the Japanese home islands.
</item 19>

<item 20>
Operation Diadem
Operation Diadem, also referred to as the Fourth Battle of Monte Cassino or, in Canada, the Battle of the Liri Valley, was an offensive operation undertaken by
the Allies of World War II (U.S. Fifth Army and British Eighth Army in May 1944, as part of the Italian Campaign of World War II.

 "Diadem" was supported by air attacks called Operation Strangle.

 The opposing force was the German 10th Army.
</item 20>
=== END ITEM id=3a809b20cec8efe5 ===

=== ITEM id=388fffd291b2ac94 ===
Gold sentences and facts:
Sentence 0: The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery , which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga . Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season .
  Fact 0.0: The following season, a cancerous desmoid tumor was found in Dravecky's pitching arm.
  Fact 0.1: On October 7, 1988, Dravecky underwent surgery.
  Fact 0.2: The surgery removed half of the deltoid muscle in Dravecky's pitching arm.
  Fact 0.3: The surgery froze the humerus bone in Dravecky's pitching arm in an effort to eliminate all of the cancerous cells.
  Fact 0.4: Doctors advised Dravecky to wait until 1990 to pitch again.
  Fact 0.5: Dravecky was determined to pitch in 1989.
  Fact 0.6: By July 1989, Dravecky was pitching in the minors.
  Fact 0.7: On August 10, Dravecky made a highly publicized return to the major leagues.
  Fact 0.8: In that return, Dravecky pitched eight innings and defeated Cincinnati 4-3.
  Fact 0.9: In his following start, five days later in Montreal, Dravecky pitched three no-hit innings.
  Fact 0.10: In the fifth inning of that start, Dravecky felt a tingling sensation in his arm.
  Fact 0.11: In the sixth inning, Dravecky started off shaky.
  Fact 0.12: In the sixth inning, Dravecky allowed a home run to the leadoff batter.
  Fact 0.13: In the sixth inning, Dravecky hit the second batter, Andrés Galarraga.
  Fact 0.14: On his first pitch to Tim Raines, Dravecky's humerus bone snapped.
  Fact 0.15: The sound of the bone breaking could be heard throughout the stadium.
  Fact 0.16: Dravecky collapsed on the mound.
  Fact 0.17: Dravecky suffered a clean break midway between his shoulder and elbow.
  Fact 0.18: The broken bone ended Dravecky's season.

Retrieved items:
<item 1>
Houston Astros
Name Position Date retired 5 Bagwell , Jeff Jeff Bagwell 1B , Coach August 26 , 2007 7 Biggio , Craig Craig Biggio C , OF , 2B August 17 , 2008 24 Wynn , Jimmy
Jimmy Wynn OF June 25 , 2005 25 Cruz , José José Cruz OF , Coach October 3 , 1992 32 Umbricht , Jim Jim Umbricht April 12 , 1965 33 Scott , Mike Mike Scott
October 3 , 1992 34 Ryan , Nolan Nolan Ryan September 29 , 1996 40 Wilson , Don Don Wilson April 13 , 1975 49 Dierker , Larry Larry Dierker P , Manager May 19 ,
2002 42 Robinson , Jackie Jackie Robinson All MLB April 15 , 1997 The number 42 is retired by Major League Baseball in honor of Jackie Robinson . Source : Out
of circulation , but not retired ( edit ) 57 : Has not been reissued since former Astros pitcher Darryl Kile died as an active player with the St. Louis
Cardinals in 2002 .
</item 1>

<item 2>
Houston Astros
McMullen showed the city of Houston that he too wanted a winning team , signing nearby Alvin , Texas native Nolan Ryan to the first million - dollar - a-year
deal . Ryan had four career no - hitters already and had struck out 383 in one season . 1980 : on the brink ( edit ) Joe Morgan returned in 1980 . Now back in
Houston with two MVP awards and two World Series rings , Morgan wanted to help make the Astros a pennant winner . The 1980 pitching staff was one of the best
Houston ever had , with the fastball of Ryan , the knuckleball of Joe Niekro and the terrifying 6 ft 8 in frame of J.R. Richard . Teams felt lucky to face Ken
Forsch , who was a double - digit winner in the previous two seasons . Richard became the first Astros pitcher to start an All - Star game . After a medical
examination three days later , Richard was told to rest his arm and he collapsed during a July 30 workout . He had suffered a stroke after a blood clot in the
arm apparently moved to his neck and cut off blood flow to the brain .
</item 2>

<item 3>
Dave Dravecky
Crisis and comeback ( edit ) The following season , a cancerous desmoid tumor was found in Dravecky 's pitching arm . On October 7 , 1988 , he underwent surgery
, which removed half of the deltoid muscle in his pitching arm and froze the humerus bone in an effort to eliminate all of the cancerous cells . Doctors advised
Dravecky to wait until 1990 to pitch again , but Dravecky was determined to pitch in 1989 . By July 1989 , he was pitching in the minors , and on August 10 , he
made a highly publicized return to the major leagues , pitching eight innings and defeating Cincinnati 4 -- 3 . In his following start , five days later in
Montreal , Dravecky pitched three no - hit innings , but in the fifth inning , he felt a tingling sensation in his arm . In the sixth inning , he started off
shaky , allowing a home run to the leadoff batter and then hitting the second batter , Andrés Galarraga .
</item 3>

<item 4>
2017 World Series
This was the first time since the 2001 World Series and 2002 World Series that back - to - back Fall Classics had a Game 7 . The starting pitchers for this game
were the same as in the third game : McCullers and Darvish . Springer doubled to open the game and scored the first run on an error by Bellinger , which allowed
Bregman to reach second base . Bregman stole third base and scored on an Altuve groundout . McCann scored the next inning on a groundout hit by the pitcher
McCullers . Springer hit a two - run home run , his fifth of the series , tying Reggie Jackson and Chase Utley for most home runs in a single World Series and
setting a new record with 29 total bases in any postseason series . As in Game 3 , Darvish lasted only ​ 1 ⁄ innings ( tying the shortest outing of his career )
and became the third pitcher with two starts of less than two innings in a World Series , and the first since Art Ditmar in the 1960 World Series .
</item 4>

<item 5>
Houston Astros
Surgery was done to save his life , but the Astros had lost their ace pitcher after a 10 -- 4 start with a stingy 1.89 ERA . Richard attempted a comeback , but
would never again pitch a big league game . After the loss of Richard and some offensive struggles , the Astros slipped to third place in the division behind
the Dodgers and the Reds . They bounced back to first with a ten - game winning streak , but the Dodgers had regained a two - game lead when they arrived in
Houston on September 9 . The Astros won the first two games of that series and the two teams were tied for the division lead . The Astros held a three - game
lead over the Dodgers with three games left in the season against the Dodgers . The Dodgers swept the series games , forcing a one - game playoff the next day .
The Astros would however win the one - game playoff 7 - 1 , and advance to their first post-season . The team would face the Philadelphia Phillies in the 1980
National League Championship Series . The Phillies sent out Steve Carlton in game one of the NLCS after a six - hour flight the night before .
</item 5>

<item 6>
2017 World Series
Morrow relieved Darvish and in the process became only the second pitcher to pitch in all seven games of a single World Series , joining Darold Knowles in the
1973 World Series . McCullers lasted only 2 ​ ⁄ innings himself ; he allowed three hits and hit a World Series record four batters . This was the first Game 7
in World Series history where neither starting pitcher got past the third inning . The Dodgers failed to score a run and left eight men on base through five
innings . Ethier , pinch hitting , scored Pederson on a single in the sixth inning for the Dodgers ' only run . They only had one hit in 13 chances with runners
in scoring position in the game . Kershaw pitched four scoreless innings of relief in the game , and in the process , he broke Orel Hershiser 's Dodgers
postseason record with his 33rd strikeout .
</item 6>

<item 7>
2017 World Series
Game 1 : The ceremonial first pitch was thrown out by members of former Dodger Jackie Robinson 's family , including his widow Rachel . The game marked the 45th
anniversary of Robinson 's death , and the 2017 season was the 70th anniversary of his breaking of the baseball color line . Keith Williams Jr. , a gospel
singer , performed `` The Star - Spangled Banner '' , the national anthem . Game 2 : Fernando Valenzuela threw out the ceremonial first pitch to Steve Yeager ;
both were introduced by retired Dodgers broadcaster Vin Scully . Country music 's Brad Paisley performed the national anthem . Game 3 : Houston Texans defensive
end J.J. Watt , who had raised $37 million for Hurricane Harvey victims , threw out the first pitch . The ball was given to him by Astros ' Hall of Famer Craig
Biggio . The national anthem was performed by Texas Air National Guard Master Sergeant Promise Harris . Game 4 : Hailey Dawson , a seven - year - old girl from
Nevada , threw out the ceremonial first pitch using a 3D printed hand . The national anthem was performed by the Houston Police Department Quartet .
</item 7>

<item 8>
2005 World Series
In the White Sox half of the fourth , Joe Crede hit what turned out to be the game - winning home run . In the bottom of the eighth , Scott Podsednik hit a
triple with Pierzynski on second off of Russ Springer for an insurance run . Roger Clemens recorded his shortest World Series start , leaving after the second
inning with 53 pitches , including 35 for strikes , due to a sore hamstring that he had previously injured ( which had caused him to also miss his last regular
season start ) as the loss went to Wandy Rodríguez . José Contreras pitched seven innings , allowing three runs on six hits for the win . Before exiting ,
Contreras allowed a leadoff double by Willie Taveras with no outs . Neal Cotts entered the game in the top of the eighth inning . It marked the first time in
five games that the White Sox had gone to their bullpen . Cotts pitched ​ ⁄ innings before Bobby Jenks was called upon by manager Ozzie Guillén to relieve him .
Guillen signaled for the large pitcher by holding his arms out wide and then up high .
</item 8>

<item 9>
Dave Dravecky
1980 : Brett 1981 : Bench 1982 : Thornton 1983 : Knight 1984 : Robinson 1985 : Reuschel 1986 : Leonard 1987 : Molitor 1988 : Oester 1989 : Dravecky 1990 : Bream
1991 : Wegman 1992 : Lansford 1993 : Olerud 1994 : Dawson 1995 : Abbott 1996 : Vizquel 1997 : Davis 1998 : Cone 1999 : Casey 2000 : Giambi 2001 : Schilling 2002
: Salmon 2003 : Moyer 2004 : Hoffman 2005 : Biggio 2006 : Loretta 2007 : Sweeney 2008 : Lester 2009 : Teahen 2010 : Hudson 2011 : Butler 2012 : Zito 2013 :
Ibañez 2014 : Gordon 2015 : Wainwright 2016 : McGowan New York / San Francisco Giants Opening Day starting pitchers Red Ames Fred Anderson Johnny Antonelli
Jesse Barnes Virgil Barnes Jim Barr Larry Benton Vida Blue Tom Bradley Madison
</item 9>

<item 10>
Dave Dravecky
Then , on his first pitch to Tim Raines , his humerus bone snapped ; the sound of it breaking could be heard throughout the stadium . Dravecky collapsed on the
mound . He 'd suffered a clean break midway between his shoulder and elbow , ending his season . The Giants won the National League pennant in 1989 ( defeating
the Chicago Cubs in the NLCS in five games ) , and in the post-game celebration , Dravecky 's arm was broken a second time when he was running out to the mound
to celebrate . A doctor examining Dravecky 's x-rays noticed a mass in his arm , which turned out to be malignant . Dravecky 's cancer had returned , ending his
career . Eighteen days later , Dravecky retired from baseball with a 64 -- 57 record with 558 strikeouts and a 3.13 ERA in 1,062 2⁄3 innings . He won the 1989
Willie Mac Award honoring his spirit and leadership .
</item 10>
=== END ITEM id=388fffd291b2ac94 ===

=== ITEM id=f0c778da290323b9 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 107 `` Watch Me '' Jann Turner Shonda Rhimes October 5 , 2017 ( 2017 - 10 - 05 ) 701 5.52 108 `` Pressing the Flesh '' Tony Goldwyn Matt Byrne October 12 , 2017 ( 2017 - 10 - 12 ) 702 5.00 109 `` Day 101 '' Scott Foley Zahir McGhee October 19 , 2017 ( 2017 - 10 - 19 ) 703 4.70 110 `` Lost Girls '' Nicole Rubio Ameni Rozsa & Austin Guzman October 26 , 2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 ) 705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 - 01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 , 2018 ( 2018 - 01 - 25 ) 708 TBD 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD 117 11 `` Army of One '' TBA TBA February 8 , 2018 ( 2018 - 02 - 08 ) 711 TBD 118 12 TBA TBA TBA March 1 , 2018 ( 2018 - 03 - 01 ) TBA TBD
  Fact 0.0: Episode 107 overall is titled 'Watch Me'.
  Fact 0.1: Episode 107 overall was directed by Jann Turner.
  Fact 0.2: Episode 107 overall was written by Shonda Rhimes.
  Fact 0.3: Episode 107 overall originally aired on October 5, 2017.
  Fact 0.4: Episode 107 overall has production code 701.
  Fact 0.5: Episode 107 overall had 5.52 million U.S. viewers.
  Fact 0.6: Episode 108 overall is titled 'Pressing the Flesh'.
  Fact 0.7: Episode 108 overall was directed by Tony Goldwyn.
  Fact 0.8: Episode 108 overall was written by Matt Byrne.
  Fact 0.9: Episode 108 overall originally aired on October 12, 2017.
  Fact 0.10: Episode 108 overall has production code 702.
  Fact 0.11: Episode 108 overall had 5.00 million U.S. viewers.
  Fact 0.12: Episode 109 overall is titled 'Day 101'.
  Fact 0.13: Episode 109 overall was directed by Scott Foley.
  Fact 0.14: Episode 109 overall was written by Zahir McGhee.
  Fact 0.15: Episode 109 overall originally aired on October 19, 2017.
  Fact 0.16: Episode 109 overall has production code 703.
  Fact 0.17: Episode 109 overall had 4.70 million U.S. viewers.
  Fact 0.18: Episode 110 overall is titled 'Lost Girls'.
  Fact 0.19: Episode 110 overall was directed by Nicole Rubio.
  Fact 0.20: Episode 110 overall was written by Ameni Rozsa and Austin Guzman.
  Fact 0.21: Episode 110 overall originally aired on October 26, 2017.
  Fact 0.22: Episode 110 overall has production code 704.
  Fact 0.23: Episode 110 overall had 4.88 million U.S. viewers.
  Fact 0.24: Episode 111 overall is episode 5 of its season and is titled 'Adventures in Babysitting'.
  Fact 0.25: Episode 111 overall was directed by Oliver Bokelberg.
  Fact 0.26: Episode 111 overall was written by Serveriano Canales and Tia Napolitano.
  Fact 0.27: Episode 111 overall originally aired on November 2, 2017.
  Fact 0.28: Episode 111 overall has production code 705.
  Fact 0.29: Episode 111 overall had 4.89 million U.S. viewers.
  Fact 0.30: Episode 112 overall is episode 6 of its season and is titled 'Vampires and Bloodsuckers'.
  Fact 0.31: Episode 112 overall was directed by Jann Turner.
  Fact 0.32: Episode 112 overall was written by Chris Van Dusen and Tia Napolitano.
  Fact 0.33: Episode 112 overall originally aired on November 9, 2017.
  Fact 0.34: Episode 112 overall has production code 706.
  Fact 0.35: Episode 112 overall had 5.00 million U.S. viewers.
  Fact 0.36: Episode 113 overall is episode 7 of its season and is titled 'Something Borrowed'.
  Fact 0.37: Episode 113 overall was directed by Sharat Raju.
  Fact 0.38: Episode 113 overall was written by Mark Fish.
  Fact 0.39: Episode 113 overall originally aired on November 16, 2017.
  Fact 0.40: Episode 113 overall has production code 707.
  Fact 0.41: Episode 113 overall had 4.97 million U.S. viewers.
  Fact 0.42: Episode 114 overall is episode 8 of its season and is titled 'Robin'.
  Fact 0.43: Episode 114 overall was directed by Daryn Okada.
  Fact 0.44: Episode 114 overall was written by Juan Carlos Fernandez.
  Fact 0.45: Episode 114 overall originally aired on January 18, 2018.
  Fact 0.46: Episode 114 overall has production code 709.
  Fact 0.47: Episode 114 overall had 5.17 million U.S. viewers.
  Fact 0.48: Episode 115 overall is episode 9 of its season and is titled 'Good People'.
  Fact 0.49: Episode 115 overall was directed by Nzingha Stewart.
  Fact 0.50: Episode 115 overall was written by Shonda Rhimes, Jess Brownell and Nicholas Nardini.
  Fact 0.51: Episode 115 overall originally aired on January 25, 2018.
  Fact 0.52: Episode 115 overall has production code 708.
  Fact 0.53: Episode 115 overall has U.S. viewership listed as TBD.
  Fact 0.54: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 0.55: Episode 116 overall has its director listed as TBA.
  Fact 0.56: Episode 116 overall has its writer listed as TBA.
  Fact 0.57: Episode 116 overall originally aired on February 1, 2018.
  Fact 0.58: Episode 116 overall has production code 710.
  Fact 0.59: Episode 116 overall has U.S. viewership listed as TBD.
  Fact 0.60: Episode 117 overall is episode 11 of its season and is titled 'Army of One'.
  Fact 0.61: Episode 117 overall has its director listed as TBA.
  Fact 0.62: Episode 117 overall has its writer listed as TBA.
  Fact 0.63: Episode 117 overall originally aired on February 8, 2018.
  Fact 0.64: Episode 117 overall has production code 711.
  Fact 0.65: Episode 117 overall has U.S. viewership listed as TBD.
  Fact 0.66: Episode 118 overall is episode 12 of its season.
  Fact 0.67: Episode 118 overall has its title, director, and writer listed as TBA.
  Fact 0.68: Episode 118 overall originally aired on March 1, 2018.
  Fact 0.69: Episode 118 overall has its production code listed as TBA.
  Fact 0.70: Episode 118 overall has U.S. viewership listed as TBD.
Sentence 1: 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01 ) 710 TBD
  Fact 1.0: Episode 116 overall is episode 10 of its season and is titled 'The People v. Olivia Pope'.
  Fact 1.1: Episode 116 overall has its director listed as TBA.
  Fact 1.2: Episode 116 overall has its writer listed as TBA.
  Fact 1.3: Episode 116 overall originally aired on February 1, 2018.
  Fact 1.4: Episode 116 overall has production code 710.
  Fact 1.5: Episode 116 overall has U.S. viewership listed as TBD.

Retrieved items:
<item 1>
List of Scandal episodes
2015 ( 2015 - 11 - 12 ) 508 7.70 78 9 `` Baby , It 's Cold Outside '' Tom Verica Mark Wilding November 19 , 2015 ( 2015 - 11 - 19 ) 509 8.13 79 10 `` It 's Hard
Out Here for a General '' Tom Verica Severiano Canales February 11 , 2016 ( 2016 - 02 - 11 ) 510 6.96 80 11 `` The Candidate '' Allison Liddi - Brown Alison
Schapker February 18 , 2016 ( 2016 - 02 - 18 ) 511A 6.09 81 12 `` Wild Card '' Allison Liddi - Brown & Tom Verica Mark Fish February 25 , 2016 ( 2016 - 02 - 25
) 511B 5.85 82 13 `` The Fish Rots from the Head '' Sharat Raju Heather Mitchell March 10 , 2016 ( 2016 - 03 - 10 ) 512 5.
</item 1>

<item 2>
List of Scandal episodes
Jess Brownell & Nicholas Nardini January 25 , 2018 ( 2018 - 01 - 25 ) 708 TBD 116 10 `` The People v. Olivia Pope '' TBA TBA February 1 , 2018 ( 2018 - 02 - 01
) 710 TBD 117 11 `` Army of One '' TBA TBA February 8 , 2018 ( 2018 - 02 - 08 ) 711 TBD 118 12 TBA TBA TBA March 1 , 2018 ( 2018 - 03 - 01 ) TBA TBD Specials (
edit ) No . Title Narrator Aired between Original air date U.S.
</item 2>

<item 3>
Scandal episodes 11–16: “A Criminal, a Whore, an Idiot and a Liar” (Stephen Cragg; Mark Fish; Jan. 17, 2013; 211; 7.93); “Truth or Consequences” (Jeannot
Szwarc; Peter Noah; Jan. 31; 212; 8.09); “Nobody Likes Babies” (Tom Verica; Mark Wilding; Feb. 7; 213
</item 3>

<item 4>
List of Scandal episodes
2017 ( 2017 - 10 - 26 ) 704 4.88 111 5 `` Adventures in Babysitting '' Oliver Bokelberg Serveriano Canales & Tia Napolitano November 2 , 2017 ( 2017 - 11 - 02 )
705 4.89 112 6 `` Vampires and Bloodsuckers '' Jann Turner Chris Van Dusen & Tia Napolitano November 9 , 2017 ( 2017 - 11 - 09 ) 706 5.00 113 7 `` Something
Borrowed '' Sharat Raju Mark Fish November 16 , 2017 ( 2017 - 11 - 16 ) 707 4.97 114 8 `` Robin '' Daryn Okada Juan Carlos Fernandez January 18 , 2018 ( 2018 -
01 - 18 ) 709 5.17 115 9 `` Good People '' Nzingha Stewart Shonda Rhimes , Jess Brownell & Nicholas Nardini January 25 ,
</item 4>

<item 5>
List of Scandal episodes
2014 ( 2014 - 03 - 13 ) 313 8.22 43 14 `` Kiss Kiss Bang Bang '' Paul McCrane Mark Fish March 20 , 2014 ( 2014 - 03 - 20 ) 314 9.08 44 15 `` Mama Said Knock You
Out '' Tony Goldwyn Zahir McGhee March 27 , 2014 ( 2014 - 03 - 27 ) 315 9.01 45 16 `` The Fluffer '' Jeannot Szwarc Chris Van Dusen & Raamla Mohamed April 3 ,
2014 ( 2014 - 04 - 03 ) 316 9.13 46 17 `` Flesh and Blood '' Debbie Allen Severiano Canales & Miguel Nolla April 10 , 2014 ( 2014 - 04 - 10 ) 317 9.23 47 18 ``
The Price of Free and Fair Elections '' Tom Verica Shonda Rhimes & Mark Wilding April 17 , 2014 ( 2014 - 04 - 17 ) 318 10.
</item 5>

<item 6>
List of Scandal episodes
2013 ( 2013 - 03 - 21 ) 216 8.51 24 17 `` Snake in the Garden '' Ron Underwood Raamla Mohamed March 28 , 2013 ( 2013 - 03 - 28 ) 217 7.97 25 18 `` Molly , You
in Danger , Girl '' Tom Verica Chris Van Dusen April 4 , 2013 ( 2013 - 04 - 04 ) 218 8.04 26 19 `` Seven Fifty - Two '' Allison Liddi - Brown Mark Fish April 25
, 2013 ( 2013 - 04 - 25 ) 219 7.90 27 20 `` A Woman Scorned '' Tony Goldwyn Zahir McGhee May 2 , 2013 ( 2013 - 05 - 02 ) 220 8.07 28 21 `` Any Questions ? ''
</item 6>

<item 7>
The excerpt lists six 2012 *Scandal* episodes: “Dirty Little Secrets” (Apr. 12; Roxann Dawson, Heather Mitchell; 7.28), “Hell Hath No Fury” (Apr. 19; Allison
Liddi-Brown, Matt Byrne; 7.21), “Enemy of the State” (Apr. 26; Michael Katleman, Richard E. Robbins; 6.86), “Crash and Burn” (May 3
</item 7>

<item 8>
List of Scandal episodes
37 18 11 `` A Criminal , a Whore , an Idiot and a Liar '' Stephen Cragg Mark Fish January 17 , 2013 ( 2013 - 01 - 17 ) 211 7.93 19 12 `` Truth or Consequences
'' Jeannot Szwarc Peter Noah January 31 , 2013 ( 2013 - 01 - 31 ) 212 8.09 20 13 `` Nobody Likes Babies '' Tom Verica Mark Wilding February 7 , 2013 ( 2013 - 02
- 07 ) 213 8.14 21 14 `` Whiskey Tango Foxtrot '' Mark Tinker Matt Byrne February 14 , 2013 ( 2013 - 02 - 14 ) 214 8.02 22 15 `` Boom Goes the Dynamite '' Randy
Zisk Jenna Bans February 21 , 2013 ( 2013 - 02 - 21 ) 215 7.68 23 16 `` Top of the Hour '' Steve Robin Heather Mitchell March 21 , 2013 ( 2013 - 03 - 21 ) 216
8.
</item 8>

<item 9>
List of Scandal episodes
2012 ( 2012 - 11 - 08 ) 205 6.06 13 6 `` Spies Like Us '' Bethany Rooney Chris Van Dusen November 15 , 2012 ( 2012 - 11 - 15 ) 206 6.02 14 7 `` Defiance '' Tom
Verica Peter Noah November 29 , 2012 ( 2012 - 11 - 29 ) 207 6.64 15 8 `` Happy Birthday , Mr. President '' Oliver Bokelberg Shonda Rhimes December 6 , 2012 (
2012 - 12 - 06 ) 208 7.39 16 9 `` Blown Away '' Jessica Yu Mark Wilding December 13 , 2012 ( 2012 - 12 - 13 ) 209 7.14 17 10 `` One for the Dog '' Steve Robin
Heather Mitchell January 10 , 2013 ( 2013 - 01 - 10 ) 210 8.37 18 11 `` A Criminal , a Whore ,
</item 9>

<item 10>
List of Scandal episodes
07 28 21 `` Any Questions ? '' Mark Tinker Matt Byrne May 9 , 2013 ( 2013 - 05 - 09 ) 221 8.87 29 22 `` White Hat 's Back On '' Tom Verica Shonda Rhimes May 16
, 2013 ( 2013 - 05 - 16 ) 222 9.12 Season 3 ( 2013 -- 14 ) ( edit ) Main article : Scandal ( season 3 ) No . overall No. in season Title Directed by Written by
Original air date Prod . code U.S. viewers ( millions ) 30 `` It 's Handled '' Tom Verica Shonda Rhimes October 3 , 2013 ( 2013 - 10 - 03 ) 301 10.52 31 ``
Guess Who 's Coming to Dinner '' Allison Liddi - Brown Heather Mitchell October 10 , 2013 ( 2013 - 10 - 10 ) 302 9.01 32 `` Mrs. Smith Goes to Washington ''
Jeannot Szwarc Matt Byrne October 17 ,
</item 10>

<item 11>
List of Scandal episodes
2017 ( 2017 - 03 - 16 ) 605 5.63 97 7 `` A Traitor Among Us '' Tom Verica Alison Schapker March 23 , 2017 ( 2017 - 03 - 23 ) 607 5.40 98 8 `` A Stomach for
Blood '' Oliver Bokelberg Severiano Canales March 30 , 2017 ( 2017 - 03 - 30 ) 608 6.57 99 9 `` Dead in the Water '' Nicole Rubio Michelle Lirtzman April 6 ,
2017 ( 2017 - 04 - 06 ) 609 5.10 100 10 `` The Decision '' Sharat Raju Johanna Lee April 13 , 2017 ( 2017 - 04 - 13 ) 610 5.35 101 11 `` Trojan Horse '' Jann
Turner Jess Brownell & Nicholas Nardini April 20 , 2017 ( 2017 - 04 - 20 ) 611 5.
</item 11>

<item 12>
List of Scandal episodes
2015 ( 2015 - 03 - 12 ) 413 8.24 63 16 `` It 's Good to Be Kink '' Paul McCrane Matt Byrne March 19 , 2015 ( 2015 - 03 - 19 ) 414 7.79 64 17 `` Put a Ring on It
'' Regina King Chris Van Dusen March 26 , 2015 ( 2015 - 03 - 26 ) 415 8.06 65 18 `` Honor Thy Father '' Jeannot Szwarc Severiano Canales April 2 , 2015 ( 2015 -
04 - 02 ) 416 7.27 66 19 `` I 'm Just a Bill '' Debbie Allen Raamla Mohamed April 16 , 2015 ( 2015 - 04 - 16 ) 417 7.86 67 20 `` First Lady Sings the Blues ''
David Rodriguez Paul William Davies April 23 , 2015 ( 2015 - 04 - 23 ) 418 7.
</item 12>

<item 13>
List of Scandal episodes
33 `` Dirty Little Secrets '' Roxann Dawson Heather Mitchell April 12 , 2012 ( 2012 - 04 - 12 ) 102 7.28 `` Hell Hath No Fury '' Allison Liddi - Brown Matt
Byrne April 19 , 2012 ( 2012 - 04 - 19 ) 103 7.21 `` Enemy of the State '' Michael Katleman Richard E. Robbins April 26 , 2012 ( 2012 - 04 - 26 ) 104 6.86 5 5
`` Crash and Burn '' Steve Robin Mark Wilding May 3 , 2012 ( 2012 - 05 - 03 ) 105 6.69 6 6 `` The Trail '' Tom Verica Jenna Bans May 10 , 2012 ( 2012 - 05 - 10
) 106 6.43 7 7 `` Grant : For the People '' Roxann Dawson Shonda Rhimes May 17 , 2012 ( 2012 - 05 - 17 ) 107 7.
</item 13>

<item 14>
List of Scandal episodes
2015 ( 2015 - 10 - 01 ) 502 9.12 72 `` Paris is Burning '' Jann Turner Matt Byrne October 8 , 2015 ( 2015 - 10 - 08 ) 503 8.76 73 `` Dog - Whistle Politics ''
Zetna Fuentes Mark Fish October 15 , 2015 ( 2015 - 10 - 15 ) 504 8.06 74 5 `` You Got Served '' Kevin Bray Zahir McGhee October 22 , 2015 ( 2015 - 10 - 22 ) 505
8.28 75 6 `` Get Out of Jail , Free '' Chandra Wilson Chris Van Dusen October 29 , 2015 ( 2015 - 10 - 29 ) 506 7.80 76 7 `` Even the Devil Deserves a Second
Chance '' Oliver Bokelberg Raamla Mohamed November 5 , 2015 ( 2015 - 11 - 05 ) 507 8.03 77 8 `` Rasputin '' John Terlesky Paul William Davies November 12 ,
</item 14>

<item 15>
List of Scandal episodes
2016 ( 2016 - 03 - 10 ) 512 5.97 83 14 `` I See You '' Paris Barclay Matt Byrne March 17 , 2016 ( 2016 - 03 - 17 ) 513 6.31 84 15 `` Pencils Down '' Regina King
Chris Van Dusen March 24 , 2016 ( 2016 - 03 - 24 ) 514 6.15 85 16 `` The Miseducation of Susan Ross '' Scott Foley Raamla Mohamed March 31 , 2016 ( 2016 - 03 -
31 ) 516 6.44 86 17 `` Thwack ! ''
</item 15>

<item 16>
List of Scandal episodes
2013 ( 2013 - 11 - 21 ) 308 8.93 38 9 `` YOLO '' Oliver Bokelberg Chris Van Dusen December 5 , 2013 ( 2013 - 12 - 05 ) 309 8.27 39 10 `` A Door Marked Exit ''
Tom Verica Zahir McGhee December 12 , 2013 ( 2013 - 12 - 12 ) 310 9.22 40 11 `` Ride , Sally , Ride '' Tom Verica Raamla Mohamed February 27 , 2014 ( 2014 - 02
- 27 ) 311 9.32 41 12 `` We Do Not Touch the First Ladies '' Oliver Bokelberg Heather Mitchell March 6 , 2014 ( 2014 - 03 - 06 ) 312 8.53 42 13 `` No Sun on the
Horizon '' Randy Zisk Matt Byrne March 13 , 2014 ( 2014 - 03 - 13 ) 313 8.
</item 16>

<item 17>
List of Scandal episodes
2015 ( 2015 - 09 - 24 ) May 12 , 2016 ( 2016 - 05 - 12 ) 16 10.68 6 16 January 26 , 2017 ( 2017 - 01 - 26 ) May 18 , 2017 ( 2017 - 05 - 18 ) 30 8.16 7 18
October 5 , 2017 ( 2017 - 10 - 05 ) April 19 , 2018 ( 2018 - 04 - 19 ) N / A N / A Episodes ( edit ) Season 1 ( 2012 ) ( edit ) Main article : Scandal ( season
1 ) No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) `` Sweet Baby '' Paul McGuigan Shonda Rhimes
April 5 , 2012 ( 2012 - 04 - 05 ) 101 7.33 `` Dirty Little Secrets '' Roxann Dawson Heather Mitchell April 12 ,
</item 17>

<item 18>
The references document *Scandal*’s broadcast history and ratings: ABC renewed it in 2017, and its final-season episode count was reported that June. Other
items cover premiere dates for the series and related shows, season rankings, and numerous weekly 2012–2015 ratings adjustments. Sources include Variety,
Deadline Hollywood, TVLine, The Wrap, and TV by the Numbers.
</item 18>

<item 19>
List of Scandal episodes
2017 ( 2017 - 04 - 20 ) 611 5.11 102 12 `` Mercy '' Nzingha Stewart Severiano Canales & Ameni Rozsa April 27 , 2017 ( 2017 - 04 - 27 ) 612 5.29 103 13 `` The
Box '' Steph Green Raamla Mohamed & Austin Guzman May 4 , 2017 ( 2017 - 05 - 04 ) 613 5.15 104 14 `` Head Games '' Zetna Fuentes Chris Van Dusen & Juan Carlos
Fernandez May 11 , 2017 ( 2017 - 05 - 11 ) 614 5.10 105 15 `` Tick Tock '' Salli Richardson - Whitfield Zahir McGhee & Michelle Lirtzman May 18 , 2017 ( 2017 -
05 - 18 ) 615 5.23 106 16 `` Transfer of Power '' Tony Goldwyn Matt Byrne & Mark Fish May 18 , 2017 ( 2017 - 05 - 18 ) 616 5.
</item 19>

<item 20>
List of Scandal episodes
2014 ( 2014 - 10 - 16 ) 404A 9.90 52 5 `` The Key '' Paul McCrane Chris Van Dusen October 23 , 2014 ( 2014 - 10 - 23 ) 404B 9.98 53 6 `` An Innocent Man ''
Jeannot Szwarc Zahir McGhee October 30 , 2014 ( 2014 - 10 - 30 ) 405 9.32 54 7 `` Baby Made a Mess '' Oliver Bokelberg Jenna Bans November 6 , 2014 ( 2014 - 11
- 06 ) 406 9.82 55 8 `` The Last Supper '' Julie Anne Robinson Allan Heinberg November 13 , 2014 ( 2014 - 11 - 13 ) 407 10.05 56 9 `` Where the Sun Do n't Shine
'' Tony Goldwyn Mark Wilding November 20 , 2014 ( 2014 - 11 - 20 ) 408 10.14 57 10 `` Run '' Tom Verica Shonda Rhimes January 29 ,
</item 20>
=== END ITEM id=f0c778da290323b9 ===

=== ITEM id=98ffe32602cca1d2 ===
Gold sentences and facts:
Sentence 0: `` Ca n't Get You Out of My Head '' is a song recorded by Australian singer Kylie Minogue for her eighth studio album , titled Fever , which she released in 2001 . The song was released in Australia by Parlophone as the lead single from the album on 8 September 2001 . It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed , and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's obsession towards her lover . The song is famous for its `` la la la '' hook .
  Fact 0.0: 'Can't Get You Out of My Head' is a song.
  Fact 0.1: 'Can't Get You Out of My Head' is recorded by Australian singer Kylie Minogue.
  Fact 0.2: 'Can't Get You Out of My Head' was recorded for Kylie Minogue's eighth studio album.
  Fact 0.3: The eighth studio album is titled Fever.
  Fact 0.4: Kylie Minogue released Fever in 2001.
  Fact 0.5: 'Can't Get You Out of My Head' was released in Australia by Parlophone.
  Fact 0.6: 'Can't Get You Out of My Head' was released in Australia as the lead single from Fever.
  Fact 0.7: The Australian release of 'Can't Get You Out of My Head' was on 8 September 2001.
  Fact 0.8: 'Can't Get You Out of My Head' was released in the United Kingdom on 17 September 2001.
  Fact 0.9: 'Can't Get You Out of My Head' was released in the United States as a single on 18 February 2002.
  Fact 0.10: 'Can't Get You Out of My Head' was jointly written by Cathy Dennis and Rob Davis.
  Fact 0.11: 'Can't Get You Out of My Head' was jointly composed by Cathy Dennis and Rob Davis.
  Fact 0.12: 'Can't Get You Out of My Head' was jointly produced by Cathy Dennis and Rob Davis.
  Fact 0.13: 'Can't Get You Out of My Head' is a midtempo dance-pop song.
  Fact 0.14: 'Can't Get You Out of My Head' lyrically details its narrator's obsession towards her lover.
  Fact 0.15: The song is famous for its 'la la la' hook.

Retrieved items:
<item 1>
Can't Get You Out of My Head
In 2013 , a survey of 700 people was conducted as part of the Manchester Science Festival to find out which song they considered the `` catchiest , '' and `` Ca
n't Get You Out of My Head '' topped the poll . Lee Barron , in his essay The Seven Ages of Kylie Minogue : Postmodernism , Identity , and Performative Mimicry
, noted that the song `` further established Minogue 's cultural and commercial relevance in the new millennium . '' He remarked that the song `` with its
hypnotic ' la la la ' refrain and the deceptively uncomplicated , catchily repetitive beats and synth - sound , marked yet another clearly defined image
transformation from the camp - infused Light Years to an emphasis upon a cool , machine - like sexuality , a trait clearly identifiable within the promotional
video for ' Ca n't Get You Out of My Head . '
</item 1>

<item 2>
The references document year-end chart rankings for “Can’t Get You Out of My Head” in 2001 and 2002, citing chart organizations and music databases in France,
Germany, Ireland, Italy, New Zealand, Switzerland, the UK, and Austria. Several entries are archived; most were retrieved in 2013, with some accessed later.
</item 2>

<item 3>
Can't Get You Out of My Head
Ca n't Get You Out of My Head - Wikipedia Ca n't Get You Out of My Head Jump to : navigation , search `` Ca n't Get You Out of My Head '' Single cover used for
CD # 02 and digital releases of the song .
</item 3>

<item 4>
Can't Get You Out of My Head
On the chart date of 29 September 2001 , `` Ca n't Get You Out of My Head '' debuted at number one on the UK Singles Chart with first week sales of 306,000
units , while `` Not Such an Innocent Girl '' debuted at number six with first week sales of 35,000 units . It spent four weeks at number one , and a total of
25 weeks inside the top 40 on the chart . The song spent a record - breaking eight weeks at number one on the airplay chart of the country and became the first
to garner 3000 radio plays in a single week . Subsequently , it became the most - played song of 2001 in the region . `` Ca n't Get You Out of My Head '' was
certified platinum by the British Phonographic Industry for shipments of 600,000 units in 2001 . The certification was upgraded to double - platinum in 2015 ,
denoting shipments of 1,200,000 units .
</item 4>

<item 5>
“Can’t Get You Out of My Head” depicts an unnamed, possibly unattainable object of obsession. Critics heard a darker, potentially destructive desire beneath its
simple lyrics and restrained vocals, contrasting it with the optimism of Minogue’s “I Should Be So Lucky”; the singer recognizes the need for self-control. Its
hypnotic “la la la” refrain and repetitive synth beat helped establish Minogue’s relevance and a cooler, machine-like sexuality. A 2013 Manchester Science
Festival survey named
</item 5>

<item 6>
Can't Get You Out of My Head
`` Limitless Joy : Kylie Minogue Interviewed '' . The Quietus . Retrieved 6 October 2013 . ^ Jump up to : `` I Wrote That : Ca n't Get You Out of My Head '' . M
Magazine . PRS for Music . 26 September 2011 . Retrieved 5 October 2013 . Jump up ^ `` The Kylie hit you ca n't get out of your head '' . BBC . 31 December 2011
. Retrieved 16 August 2013 . ^ Jump up to : Inglis , Sam ( May 2002 ) . `` People + Opinion : Rob Davis '' . Sound on Sound . SOS Publications Group . Archived
from the original on 2004 - 02 - 28 . Retrieved 25 June 2014 . Jump up ^ Dorian , Lynskey ( 21 May 2012 ) . `` The best No 1 records : Kylie Minogue -- Ca n't
Get You Out of My Head '' . The Guardian . Retrieved 22 July 2013 .
</item 6>

<item 7>
Can't Get You Out of My Head
In 2012 , Priya Elan from NME ranked the song at number four on his `` The Greatest Pop Songs in History '' list , saying : `` It was unlike any song I remember
hearing before . '' In 2012 , The Guardian included the song in their list of `` The Best Number One Records , '' labelling it to be `` sleek , Arctic - blue
minimalism , like an emotionally thwarted retelling of Donna Summer 's `` I Feel Love . '' In the same year , PRS for Music , a UK copyright collection society
and performance rights organisation which collects royalties on behalf of songwriters and composers , named `` Ca n't Get You Out of My Head '' the `` Most
Popular Song of the Decade '' as it received the highest airplay and live covers in the 2000s ( decade ) . Minogue performing `` Ca n't Get You Out of My Head
'' during her KylieX Tour ( 2008 ) .
</item 7>

<item 8>
Can't Get You Out of My Head
It is considered to be Minogue 's strongest commercial breakthrough in the United States and is said to have been the reason behind the success of its parent
album Fever in the region . `` Ca n't Get You Out of My Head '' is also recognized as Minogue 's signature song and was a defining point in her musical career .
In 2012 , the song was re-recorded for inclusion in Minogue 's orchestral compilation album , The Abbey Road Sessions . Contents ( hide ) 1 Background and
recording 2 Composition 3 Critical reception 4 Commercial performance 5 Music video 5.1 Development and synopsis 5.2 Legacy 6 Live performances 7 Legacy 7.1
Commercial impact 7.2 Cultural impact 8 Formats and track listings 9 Charts 9.1 Weekly charts 9.2 Year - end charts 9.3 Decade - end charts 9.4 All Time Charts
10 Certifications 11 References 12 Further reading 13 External links Background and Recording ( edit ) In 2000 , Minogue signed to the Parlophone Records label
and released her seventh studio album , Light Years .
</item 8>

<item 9>
“Can’t Get You Out of My Head,” written and produced by Cathy Dennis and Rob Davis, became Kylie Minogue’s signature song and a defining career moment. It
marked her strongest commercial breakthrough in the US and helped drive the success of its parent album, *Fever*. The duo had originally been commissioned to
write a song for S Club 7. Minogue recalled being captivated by the demo. She re-recorded the song for her 2012 orchestral album, *The Abbey
</item 9>

<item 10>
Can't Get You Out of My Head
It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed ,
and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's
obsession towards her lover . The song is famous for its `` la la la '' hook . In addition to positive reviews from music critics , `` Ca n't Get You Out of My
Head '' found commercial success on a large scale . It peaked at number one on the charts of Austria , Belgium , France , Germany , Italy , Poland , Switzerland
, the United Kingdom , and every other European country excluding Finland . It also topped the charts of Minogue 's native country Australia , Canada and New
Zealand . In the United States , the song peaked at number seven on the US Billboard Hot 100 chart , becoming Minogue 's biggest hit in the region since `` The
Loco - Motion '' . `` Ca n't Get You Out of My Head '' reportedly reached number one in 40 countries across the globe .
</item 10>

<item 11>
Can't Get You Out of My Head
The music , excluding the guitar part , was programmed using Korg Triton workstation via MIDI . Dennis later remarked : `` Even though Kylie was n't the first
artist to be offered the song , I do n't believe it was meant to go to anyone other than Kylie , and I do n't believe anyone else would have done the incredible
job she did with it , with the video , looking super-hot ! '' Composition ( edit ) `` Ca n't Get You Out of My Head '' A 21 - second sample of `` Ca n't Get You
Out of My Head '' containing the hook and part of the chorus of the song . The song is known for its `` la la la '' hook . Problems playing this file ? See
media help . `` Ca n't Get You Out of My Head '' is a `` robotic '' midtempo dance - pop song , with a tempo of 126 beats per minute .
</item 11>

<item 12>
Can't Get You Out of My Head
Billboard 's Jason Lipshutz felt that `` the metallic production would n't carry quite as much of its impact if Minogue had attempted to outshine it ; wisely ,
her voice operates alongside it , finding renewed power in its drive '' , concluding that `` almost 15 years after its release , it still sounds fresh , forward
- thinking and alive '' . The Abbey Road Sessions -- version of the song received generally positive reviews . Tim Sendra from AllMusic felt that `` most
interesting reboot '' in the album took place on `` Ca n't Get You Out of My Head , '' saying that the `` insistent strings push the song along with a tightly
coiled electricity that is impossible to resist . '' He also picked the song as a highlight on the album . Sal Cinquemani from Slant Magazine chose the song as
one of the `` standouts '' on the album , saying that its arrangement `` compensate for the lack of synthetic dance beats and vocal effects . '' Tania Zeine
from ARIA Charts described the track as a `` powerful violin ballad with the accompaniment of a large orchestra throughout the remainder . ''
</item 12>

<item 13>
“Can’t Get You Out of My Head” is a robotic, midtempo dance-pop song at 126 BPM, famous for its “la la la” hook. Its music, apart from the guitar part, was
programmed on a Korg Triton workstation via MIDI. Dennis said Kylie was the right artist for the song and praised her performance and video.
</item 13>

<item 14>
“Can’t Get You Out of My Head” is a synth-pop/dance-pop single by Australian singer Kylie Minogue, released by Parlophone on 8 September 2001 as the lead single
from her eighth album, *Fever*. Recorded in London, it runs 3:50 and was written and produced by Cathy Dennis and Rob Davis. Its B-sides are “Boy” and
“Rendezvous at Sunset.”
</item 14>

<item 15>
Can't Get You Out of My Head
In late 2012 , `` Ca n't Get You Out of My Head '' was re-recorded by Minogue for inclusion in her orchestral compilation album , The Abbey Road Sessions . On
the album , Minogue reworked 16 of her past songs with an orchestra , which , according to Nick Levine from BBC Music , `` re-imagine them without the disco
glitz and vocal effects . '' The Abbey Road Sessions - version of `` Ca n't Get You Out of My Head '' features a `` more dramatic , fully fleshed out '' musical
arrangement , and follows a pizzicato playing technique , in which the strings of a string instrument are continuously plucked . Critical reception ( edit )
Minogue performing `` Ca n't Get You Out of My Head '' during her 2009 North American For You , For Me Tour . The song received overwhelming critical acclaim ,
subsequently being cited as one of the greatest songs of the 2000s . Chris True from AllMusic picked the song as a highlight of Fever , commenting that it ``
pulses and grooves like no other she 's ( Minogue 's ) recorded . ''
</item 15>

<item 16>
Can't Get You Out of My Head
My A&R at the time , Miles Leonard and Jamie Nelson , said , `` We 've got something . Come into the office . We 've got to play you something . '' So I went to
the EMI office , and I had the same reaction you did , about 20 seconds in . I could n't even fathom what I was hearing . It just ... did something . I was
beside myself . Then at the end of the song , panic set in . I was saying `` Are you sure we 've got this song ? Do n't tell me that we do n't ! Is it secured ?
Can we have it ? '' And we did ! And that kick - started a whole different phase in my career . -- Minogue , about her reaction to hearing the demo of the song
. `` Ca n't Get You Out of My Head '' was jointly written , composed , and produced by Cathy Dennis and Rob Davis . Dennis and Davis had been brought together
by British artist manager Simon Fuller , who wanted the duo to come up with a song for British pop group S Club 7 .
</item 16>

<item 17>
Released in the UK on 17 September 2001 and in the US on 18 February 2002, Kylie Minogue’s “Can’t Get You Out of My Head” was written and produced by Cathy
Dennis and Rob Davis. The midtempo dance-pop song, known for its “la la la” hook, describes obsessive love. It topped charts across Europe, Australia, Canada
and New Zealand, reportedly reaching No. 1 in 40 countries, and peaked at No.
</item 17>

<item 18>
Can't Get You Out of My Head
The song was recorded using Cubase music software , which Davis ran on his Mac computer . Davis began playing an acoustic guitar and ran a 125 beats per minute
drum loop , on which Dennis , herself a singer who had enjoyed chart success in the United States , began singing the line `` I just ca n't get you out of my
head '' in the key of D minor . After three and a half hours , the demo was recorded and the vocals were laid afterwards . Dennis called their recording setup
for the song `` the most primitive set - up you could imagine ! Different producers work in different ways . But it 's good to be reminded you do n't have to be
reliant on equipment . A song is about melody and lyrics and being able to take something away in your memory that is going to haunt you . '' She also regarded
their production as a `` very natural and fluid process , '' saying : `` We know how hard we work sometimes to write songs and then spend months picking them to
pieces , but this was the easiest process , the chemicals were all happy and working together . ''
</item 18>

<item 19>
Can't Get You Out of My Head
Through the lyrics of the song , its singer expresses an obsession with an anonymous figure . Dorian Lynskey from The Guardian termed the song a `` mystery ''
as Minogue never reveals the identity of her object of infatuation . The critic suggested that the person Minogue is referring to is either `` a partner , an
evasive one - night stand or someone who does n't know she exists . '' Writing for the same newspaper , Everett True identified a `` darker element '' in the
simple lyrics and felt this sentiment was echoed in Minogue 's restrained vocals . Further , True emphasised that while Minogue 's 1987 single `` I Should Be So
Lucky '' had presented an optimistic romantic future , `` Ca n't Get You Out of My Head '' focuses on an `` unhealthy '' and potentially destructive obsession .
He also noted that in the former song , Minogue played `` the wide - eyed ingénue with alacrity , '' but in the latter song she is aware of the harmful nature
of her infatuation , calling it a `` desire that is wholly dependent on her own self - control . ''
</item 19>

<item 20>
Can't Get You Out of My Head
: 26 Digital download `` Ca n't Get You Out of My Head '' -- 3 : 52 `` Boy '' -- 3 : 48 Charts ( edit ) Weekly charts ( edit ) Chart ( 2001 -- 02 ) Peak
position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 ) Belgium ( Ultratop 50 Flanders ) Belgium ( Ultratop 50 Wallonia ) Brazil ( ABPD ) Canada ( Canadian
Hot 100 ) Denmark ( Tracklisten ) Finland ( Suomen virallinen lista ) 5 France ( SNEP ) Germany ( Official German Charts ) Greece ( IFPI Greece ) Ireland ( IRMA
) Italy ( FIMI ) Netherlands ( Single Top 100 ) New Zealand ( Recorded Music NZ ) Norway ( VG - lista ) Poland ( Polish Singles Chart ) Portugal ( Billboard )
Romania ( Romanian Top 100 ) Scotland ( Official Charts Company ) South Africa ( RiSA ) Spain ( PROMUSICAE ) Sweden ( Sverigetopplistan ) Switzerland (
Schweizer Hitparade ) UK Singles ( Official Charts Company ) US Billboard Hot 100 7 US Adult Top 40 ( Billboard ) 23 US Dance Club Songs ( Billboard )
</item 20>
=== END ITEM id=98ffe32602cca1d2 ===
