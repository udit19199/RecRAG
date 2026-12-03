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

=== ITEM id=dfa1762e345cf639 ===
Gold sentences and facts:
Sentence 0: Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox. Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition, Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All Time.
  Fact 0.0: Martin Seamus 'Marty' McFly is a fictional character.
  Fact 0.1: Marty McFly is the main protagonist of the Back to the Future trilogy.
  Fact 0.2: Marty McFly is portrayed by actor Michael J. Fox.
  Fact 0.3: Marty also appears in the animated series.
  Fact 0.4: Marty is voiced by David Kaufman in the animated series.
  Fact 0.5: In the videogame by Telltale Games, Marty is voiced by A.J. Locascio.
  Fact 0.6: Fox voiced Marty's future counterparts at the end of the game.
  Fact 0.7: In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All Time.
Sentence 1: The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
  Fact 1.0: The character Jennifer was played by Claudia Wells in Back to the Future.
  Fact 1.1: Wells was not available to film the sequels for personal reasons.
  Fact 1.2: The role of Jennifer was recast to Elisabeth Shue.
  Fact 1.3: Wells reprised her role as Jennifer in Back to the Future: The Game.
  Fact 1.4: In the game, Wells played Jennifer as a punk rock version of her character.
  Fact 1.5: The opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place.
  Fact 1.6: The opening scene was re-shot rather than using the ending of Back to the Future.
  Fact 1.7: In the spin-off Back to the Future: The Animated Series, Jennifer was voiced by Cathy Cavadini.

Retrieved items:
<item 1>
Back to the Future Part II
Back to the Future Part II is a 1989 American science fiction film directed by Robert Zemeckis and written by Bob Gale. It is the sequel to the 1985 film Back
to the Future and the second installment in the Back to the Future trilogy. The film stars Michael J. Fox, Christopher Lloyd, Thomas F. Wilson, and Lea
Thompson. In the plot, Marty McFly (Fox) and his friend Dr. Emmett ``Doc ''Brown (Lloyd) travel to 2015, where bully Biff Tannen (Wilson) steals Doc's DeLorean
time machine and uses it to alter history for the worse.
</item 1>

<item 2>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 2>

<item 3>
Back to the Future
Back to the Future is a 1985 American science - fiction adventure comedy film directed by Robert Zemeckis and written by Zemeckis and Bob Gale. It stars Michael
J. Fox as teenager Marty McFly, who is sent back in time to 1955, where he meets his future parents in high school and accidentally becomes his mother's
romantic interest. Christopher Lloyd portrays the eccentric scientist Dr. Emmett ``Doc ''Brown, Marty's friend who helps him repair the damage to history by
helping Marty cause his parents to fall in love. Marty and Doc must also find a way to return Marty to 1985.
</item 3>

<item 4>
List of Back to the Future characters
The character was played by Claudia Wells in Back to the Future. However, Wells was not available to film the sequels for personal reasons, and the role was
recast to Elisabeth Shue although Wells reprised her role as Jennifer in Back to the Future: The Game as a punk rock version of her character. Consequently, the
opening scene of Back to the Future Part II was re-shot with Shue taking Wells' place, rather than using the ending of Back to the Future. In the spin - off
Back to the Future: the Animated Series, Jennifer was voiced by Cathy Cavadini.
</item 4>

<item 5>
Marty McFly
Martin Seamus ``Marty ''McFly is a fictional character and the main protagonist of the Back to the Future trilogy. He is portrayed by actor Michael J. Fox.
Marty also appears in the animated series, where he was voiced by David Kaufman. In the videogame by Telltale Games, he is voiced by A.J. Locascio; in addition,
Fox voiced Marty's future counterparts at the end of the game. In 2008, Marty McFly was selected by Empire magazine as the 12th Greatest Movie Character of All
Time.
</item 5>

<item 6>
Back to the Future Part II
On October 26, 1985, Dr. Emmett Brown arrives in his flying time machine and persuades Marty McFly and his girlfriend, Jennifer Parker, to come back to the
future with him to help their future children. Biff Tannen witnesses their departure. They arrive on October 21, 2015, where Doc electronically knocks out
Jennifer and leaves her asleep in an alley, explaining that she should not have too much knowledge of future events. He has Marty pose as his own son and
lookalike Marty Jr. to refuse an offer to participate in a robbery with Biff's grandson Griff, thus saving both of Marty's children from prison.
</item 6>

<item 7>
Back to the Future (franchise)
The "Back to the Future" franchise is an American science fiction–adventure comedy film series written and directed by Robert Zemeckis, produced by Bob Gale and
Neil Canton for Steven Spielberg's Amblin Entertainment, and distributed by Universal Pictures. The franchise follows the adventures of a high school student,
Marty McFly (Michael J. Fox), and an eccentric scientist, Dr. Emmett L. Brown (Christopher Lloyd), as they use a DeLorean time machine to time travel to
different periods in the history of Hill Valley, California.
</item 7>

<item 8>
Claudia Wells
Claudia Grace Wells (born July 5, 1966) is an American actress best known for her role as Jennifer Parker in the film Back to the Future (1985).
</item 8>

<item 9>
List of Back to the Future characters
Marty Jr. and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 9>

<item 10>
List of Back to the Future characters
Marty (Jr.) and Marlene McFly (both portrayed by Michael J. Fox) are Marty McFly and Jennifer Parker's future fraternal twin son and daughter in Part II.
</item 10>
=== END ITEM id=dfa1762e345cf639 ===

=== ITEM id=2c3a06e7f5de4e3b ===
Gold sentences and facts:
Sentence 0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 0.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 0.1: The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division.
  Fact 0.2: The Indians have played at Progressive Field since a date the sentence does not give.
  Fact 0.3: The Indians' spring training facility is Goodyear Ballpark in Goodyear, Arizona.
  Fact 0.4: Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948.
  Fact 0.5: Since their establishment as a major league franchise in 1901, the Indians have won 10 Central Division titles.
  Fact 0.6: Since their establishment as a major league franchise in 1901, the Indians have won six American League pennants.
  Fact 0.7: The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
Sentence 1: Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
  Fact 1.0: Pete Rose holds the Major League record for most career hits, with 4,256.
  Fact 1.1: Rose and Ty Cobb are the only players with 4,000 career hits.
  Fact 1.2: George Davis was the first switch hitter to collect 2,000 hits.
  Fact 1.3: George Davis collected his 2,000 hits during the 1902 season.
  Fact 1.4: Ichiro Suzuki is the current active leader in career hits.
Sentence 2: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 2.0: Wilson was released by the Indians following the 1986 season.
  Fact 2.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988.
  Fact 2.2: Wilson played five games for the Seattle Mariners in the 1989 season.

Retrieved items:
<item 1>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 1>

<item 2>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 2>

<item 3>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 3>

<item 4>
Ichiro Suzuki
Ichiro Suzuki / ˈiːtʃɪroʊ suːˈzuːki / (鈴木一朗, Suzuki Ichirō, born October 22, 1973), often referred to mononymously as Ichiro (イチロー, Ichirō), is a Japanese
professional baseball outfielder. With 27 seasons combined in top - level professional leagues, he spent the bulk of his career with two teams: nine seasons
with the Orix Blue Wave of Nippon Professional Baseball (NPB) in Japan, where he began his career, and 12 with the Seattle Mariners of Major League Baseball
(MLB) in the United States. After playing for the Mariners, he played two and a half seasons in MLB with the New York Yankees before signing with the Miami
Marlins. Ichiro played three seasons with the Marlins before returning to the Mariners in 2018. Ichiro established a number of batting records, including MLB's
single - season record for hits with 262. He achieved 10 consecutive 200 - hit seasons, the longest streak by any player in history.
</item 4>

<item 5>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 5>

<item 6>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 6>

<item 7>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
</item 7>

<item 8>
List of Major League Baseball career hits leaders
Pete Rose holds the Major League record for most career hits, with 4,256. Rose and Ty Cobb are the only players with 4,000 career hits. George Davis was the
first switch hitter to collect 2,000 hits, doing so during the 1902 season. Ichiro Suzuki is the current active leader.
</item 8>

<item 9>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 9>

<item 10>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 10>
=== END ITEM id=2c3a06e7f5de4e3b ===

=== ITEM id=f3c10cc7052832f8 ===
Gold sentences and facts:
Sentence 0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 0.0: Western European states discovered new maritime trade routes.
  Fact 0.1: The new maritime trade routes allowed Western European states to avoid the Ottoman trade monopoly.
Sentence 1: Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of Borikham lies to the north.
  Fact 1.0: Na Khaulom, also called Ban Na Khaulom, is a village in Bolikhamsai Province in western Laos.
  Fact 1.1: Na Khaulom lies in Paksan District.
  Fact 1.2: Na Khaulom lies to the east, by road, of Nong Boua and Paksan.
  Fact 1.3: Na Khaulom is near the border with Thailand.
  Fact 1.4: Na Khaulom is the eastern point of the road leading out of Paksan.
  Fact 1.5: At Na Khaulom the road splits north-south.
  Fact 1.6: The small town of Borikham lies to the north of Na Khaulom.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.3: Myanmar lies to the southeast of the Himalayas.
  Fact 2.4: The Bay of Bengal lies to the west of Myanmar.
  Fact 2.5: The Andaman Sea lies to the south of Myanmar.
  Fact 2.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 3.2: The Toungoo dynasty restored a smaller, more manageable kingdom encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.4: The crown completely replaced hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.6: The Toungoo dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 3.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.8: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 3.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 1>

<item 2>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 2>

<item 3>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 3>

<item 4>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 4>

<item 5>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 5>

<item 6>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 6>

<item 7>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 7>

<item 8>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 8>

<item 9>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 9>

<item 10>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 10>
=== END ITEM id=f3c10cc7052832f8 ===

=== ITEM id=6d0ac3914678691e ===
Gold sentences and facts:
Sentence 0: The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755 residents.
  Fact 0.0: The capital of Tennessee is Nashville.
  Fact 0.1: Knoxville, Kingston, and Murfreesboro have all served as state capitals of Tennessee in the past.
  Fact 0.2: Memphis has the largest population of any city in Tennessee.
  Fact 0.3: Nashville's 13-county metropolitan area has been Tennessee's largest since c. 1990.
  Fact 0.4: Chattanooga is in the eastern part of Tennessee near the Great Smoky Mountains.
  Fact 0.5: Knoxville is in the eastern part of Tennessee near the Great Smoky Mountains.
  Fact 0.6: Chattanooga has approximately one-third of the population of Memphis or Nashville.
  Fact 0.7: Knoxville has approximately one-third of the population of Memphis or Nashville.
  Fact 0.8: The city of Clarksville is a fifth significant population center in Tennessee.
  Fact 0.9: Clarksville is some 45 miles (72 km) northwest of Nashville.
  Fact 0.10: Murfreesboro is the sixth-largest city in Tennessee.
  Fact 0.11: Murfreesboro consists of some 108,755 residents.
Sentence 1: Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a nurse graduate student. Together they had two daughters.
  Fact 1.0: Lisenbee was born on September 23, 1898, in Clarksville, Tennessee.
  Fact 1.1: Lisenbee's parents were John M. Lisenbee and Sarah Adiline Lisenbee.
  Fact 1.2: Lisenbee's parents were both of Clarksville.
  Fact 1.3: Lisenbee was the second of six children.
  Fact 1.4: Lisenbee attended Southwestern Presbyterian University.
  Fact 1.5: Southwestern Presbyterian University is now Austin Peay State University in Clarksville, Tennessee.
  Fact 1.6: Lisenbee was married to Ms. Carrie West, a nurse graduate student.
  Fact 1.7: Lisenbee and Carrie West had two daughters.

Retrieved items:
<item 1>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 1>

<item 2>
Catlettsburg, Tennessee
Catlettsburg is an unincorporated community in Sevier County, Tennessee, United States. It is accessible via Tennessee Route 66 and Tennessee Secondary Primary
Route 338, north of downtown Sevierville.
</item 2>

<item 3>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 3>

<item 4>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 4>

<item 5>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 5>

<item 6>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 6>

<item 7>
Denny P. Hadley House
The Denny P. Hadley House is a property in Brentwood, Tennessee, United States, that dates from c.1840 and that was listed on the National Register of Historic
Places in 1988. It has also been known as Green Pastures and as Hadleywood.
</item 7>

<item 8>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 8>

<item 9>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 9>

<item 10>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 10>

<item 11>
Hadashville, Manitoba
Hadashville is a small community in eastern Manitoba, Canada. It is located about 100 kilometres east of Winnipeg on Highway 11, 2 miles north of the
Trans-Canada Highway. Hadashville is located in the Whitemouth River watershed north of the Sandilands Provincial Forest. Administratively, it is part of the
Rural Municipality of Reynolds. It has sandy soil, many farms, and is surrounded by the boreal forest. This Whitemouth River area is very close to the western
edge of the Canadian Shield, and just north of the United States border.
</item 11>

<item 12>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 12>

<item 13>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 13>

<item 14>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 14>

<item 15>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 15>

<item 16>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 16>

<item 17>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 17>

<item 18>
Gleason, Tennessee
Gleason is a town in Weakley County, Tennessee, United States. The population was 1,375 at the 2017 census. The city also holds the annual Tater Town Parade and
festival in the fall, and the Hometown Christmas event in the winter. The Ladies High School basketball team, the Lady Bulldogs, has won the State Championship
on three separate occasions, in 1992, 1999 and 2007.
</item 18>

<item 19>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 19>

<item 20>
Tennessee
Stretching west from the Blue Ridge for approximately 55 miles (89 km) is the Ridge and Valley region, in which numerous tributaries join to form the Tennessee
River in the Tennessee Valley. This area of Tennessee is covered by fertile valleys separated by wooded ridges, such as Bays Mountain and Clinch Mountain. The
western section of the Tennessee Valley, where the depressions become broader and the ridges become lower, is called the Great Valley. In this valley are
numerous towns and two of the region's three urban areas, Knoxville, the 3rd largest city in the state, and Chattanooga, the 4th largest city in the state. The
third urban area, the Tri-Cities, comprising Bristol, Johnson City, and Kingsport and their environs, is located to the northeast of Knoxville.
</item 20>
=== END ITEM id=6d0ac3914678691e ===
