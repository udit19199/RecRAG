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

This file has 2 items.

=== ITEM id=a0862e748285a416 ===
Gold sentences and facts:
Sentence 0: Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong District, Champasak Province, southern Laos.
  Fact 0.0: Khong Island, also called Don Khong, is the largest island in the Si Phan Don riverine archipelago.
  Fact 0.1: Khong Island is the seat of administration in the Si Phan Don riverine archipelago.
  Fact 0.2: Khong Island is located in the Mekong River.
  Fact 0.3: Khong Island is in Khong District, Champasak Province, southern Laos.
Sentence 1: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 1.0: Myanmar, also known as Burma, is the northwestern-most country of mainland Southeast Asia.
  Fact 1.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 1.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 1.3: Myanmar lies to the southeast of the Himalayas.
  Fact 1.4: The Bay of Bengal lies to the west of Myanmar.
  Fact 1.5: The Andaman Sea lies to the south of Myanmar.
  Fact 1.6: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 2: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 2.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 2.1: The dynasty defeated Siam in 1614.
  Fact 2.2: The dynasty restored a smaller, more manageable kingdom encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 2.3: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 2.4: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 2.5: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 2.6: The dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 2.7: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 2.8: From the 1720s onward, the kingdom was beset with a nagging rebellion in Lan Na.
  Fact 2.9: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 2.10: Hanthawaddy forces sacked Ava in 1752.
  Fact 2.11: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 3: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 3.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 3.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 3.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 3.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 3.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage.
  Fact 3.5: The Ajuran Empire's new coinage followed the Ottoman pattern.
  Fact 3.6: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.

Retrieved items:
<item 1>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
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
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 4>

<item 5>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 5>

<item 6>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 6>

<item 7>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 7>

<item 8>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 8>

<item 9>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 9>

<item 10>
Coinage of India
The Gupta Empire produced large numbers of gold coins depicting the Gupta kings performing various rituals, as well as silver coins clearly influenced by those
of the earlier Western Satraps by Chandragupta II.
</item 10>
=== END ITEM id=a0862e748285a416 ===

=== ITEM id=b18d7623269f98a1 ===
Gold sentences and facts:
Sentence 0: The LeMat revolver was a. 42 or. 36 caliber cap & ball black powder revolver invented by Jean Alexandre LeMat of New Orleans, which featured an unusual secondary 20 gauge smooth - bore barrel capable of firing buckshot. It saw service with the armed forces of the Confederate States of America during the American Civil War of 1861 -- 65 and the Army of the Government of National Defense during the Franco - Prussian War.
  Fact 0.0: The LeMat revolver was a .42 or .36 caliber cap & ball black powder revolver.
  Fact 0.1: The LeMat revolver was invented by Jean Alexandre LeMat of New Orleans.
  Fact 0.2: The LeMat revolver featured an unusual secondary 20 gauge smooth-bore barrel.
  Fact 0.3: The secondary 20 gauge smooth-bore barrel of the LeMat revolver is capable of firing buckshot.
  Fact 0.4: The LeMat revolver saw service with the armed forces of the Confederate States of America during the American Civil War of 1861-65.
  Fact 0.5: The LeMat revolver saw service with the Army of the Government of National Defense during the Franco-Prussian War.
Sentence 1: Riders of the Purple Sage is a 1996 TV-movie based on the Western novel by Zane Grey, directed by Charles Haid, adapted by Gil Dennis, and starring Ed Harris as Lassiter and Amy Madigan as Jane Withersteen. This TNT Original Production is the fifth screen adaptation of Grey's novel across an eight-decade span.
  Fact 1.0: Riders of the Purple Sage is a 1996 TV-movie.
  Fact 1.1: Riders of the Purple Sage is based on the Western novel by Zane Grey.
  Fact 1.2: Riders of the Purple Sage was directed by Charles Haid.
  Fact 1.3: Riders of the Purple Sage was adapted by Gil Dennis.
  Fact 1.4: Ed Harris stars as Lassiter in Riders of the Purple Sage.
  Fact 1.5: Amy Madigan stars as Jane Withersteen in Riders of the Purple Sage.
  Fact 1.6: Riders of the Purple Sage is a TNT Original Production.
  Fact 1.7: Riders of the Purple Sage is the fifth screen adaptation of Zane Grey's novel.
  Fact 1.8: The screen adaptations of Zane Grey's novel span an eight-decade period.

Retrieved items:
<item 1>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White Oak Pictures MGM Television Hulu Originals Release
Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 1>

<item 2>
Proud Mary (film)
Mary is a successful hitwoman working for an organized crime family in Boston. However, her life is completely shifted when she meets a young boy whose path she
crosses when a professional hit goes wrong and she leaves the boy orphaned.
</item 2>

<item 3>
John Connor
In The Terminator, John is mentioned and is the basis of the film. The Terminator (Arnold Schwarzenegger) is attempting to kill Sarah Connor (Linda Hamilton)
because she will be his mother, but does not make a physical appearance. However, at the end of the film, Sarah is shown to be pregnant with John.
</item 3>

<item 4>
Steve Smith (American Dad!)
Steven Anita ``Steve ''Smith is a fictional character in the animated television series American Dad!, voiced by Scott Grimes. He is Stan and Francine Smith's
only son and Hayley's younger brother as well as the youngest of the series' six main characters.
</item 4>

<item 5>
Hank Schrader
Walt begs Jack to spare Hank, offering him $80 million in exchange for his brother - in - law's life. Hank refuses to beg for his life, however, and asks how
such an intelligent man as Walt could be too naive to see that Jack had already made his decision. Hank then tells Jack to do what he has to do, at which point
Jack shoots him in the head, killing him.
</item 5>

<item 6>
Lost in Space (film)
William Hurt as Professor John Robinson Mimi Rogers as Professor Maureen Robinson Heather Graham as Dr. Judy Robinson Lacey Chabert as Penny Robinson Jack
Johnson as Will Robinson Matt LeBlanc as Major Don West Gary Oldman as Dr. Zachary Smith / Spider Smith Dick Tufeld as the voice of the Robot Jared Harris as
Older Will Robinson Lennie James as Jeb Walker
</item 6>

<item 7>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 7>

<item 8>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 8>

<item 9>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 9>

<item 10>
List of American Horror Story: Roanoke characters
He offers to bring Lee to her daughter, but only for $25,000, causing an enraged Matt evicts him from their property, accusing him of being a fraud. In an
attempt to prove he is n't, he displays knowledge of Lee's oldest daughter, Emily. Lee continues to seek his services, and has him negotiate the return of
Flora. He makes a deal with the Butcher that Flora will be returned if they move out of the house. While taking an Uber back to his hotel, he sees Flora run
across the road. He abandons the Uber and pursues her in the woods, but is captured by the Butcher and her acolytes, and is killed and disemboweled for their
first sacrifice.
</item 10>

<item 11>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 11>

<item 12>
Manu Bennett
Jonathan Manu Bennett (born 10 October 1969) is a New Zealand - Australian actor. He is primarily known for portraying characters in epic fantasy works, such as
Crixus in the TV series Spartacus, Allanon in The Shannara Chronicles, Slade Wilson / Deathstroke in Arrow, and Azog the Defiler in the Hobbit film trilogy.
</item 12>

<item 13>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 13>

<item 14>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 14>

<item 15>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 15>

<item 16>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 16>

<item 17>
List of The West Wing characters
Andrea 'Andy' Wyatt is a fictional character in the television serial drama The West Wing, played by Kathleen York. She is a recurring character throughout the
first five seasons and final seventh season. A Democratic member of the United States House of Representatives for the state of Maryland, she is a strong ally
of the Bartlett White House and former wife of communications director, Toby Ziegler.
</item 17>

<item 18>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle (2004 -- 2012), Lila West in the Showtime
series Dexter (2007), Gaia in the Starz miniseries Spartacus: Gods of the Arena (2011), Olivia Charles in The CW series Ringer (2011 -- 2012), Helena G. Wells
in the Syfy series Warehouse 13 (2010 -- 2014), Stahma Tarr in the Syfy series Defiance (2013 -- 2015), Fiona / the Black Fairy in the ABC series Once Upon a
Time (2016 -- 2017) and Antoinette in the CW series The Originals (2018).
</item 18>

<item 19>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale. She was nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series for the latter role.
</item 19>

<item 20>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 20>

<item 21>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 21>

<item 22>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 22>

<item 23>
Heavy machine gun
The continued need for a longer-range machine gun with anti-materiel capability to bridge the gap between exclusively anti-infantry weapons and exclusively
anti-materiel weapons has led to the widespread adoption and modernization of the class, and most nations' armed forces are equipped with some type of HMG.
</item 23>

<item 24>
Karen Page
Karen's father, Dr. Paxton Page, fakes his own kidnapping and death so that he can assume the guise of the villain Death's - Head. Karen returns to her parents'
home in Fagan Corners, Vermont to investigate her father's disappearance. Daredevil follows her. In the ensuing battle between Daredevil and Death's Head,
Death's Head spills a vat of molten cobalt over Daredevil, but realizes that Karen is endangered. This brings him back to his senses, and he pushes Daredevil
and Karen to safety. He appears to die in this act of self - sacrifice, when he is coated in the molten cobalt. After the battle with Death's Head, Daredevil
reveals his true identity to Karen. She constantly fears for Matt's safety, but he can not give up fighting crime. Karen eventually leaves him and moves to
California to pursue an acting career. She finds work as an actress in a daytime soap opera.
</item 24>

<item 25>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 25>

<item 26>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale, for which she was nominated for the Primetime Emmy Award for Outstanding Supporting Actress
in a Drama Series.
</item 26>

<item 27>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 27>

<item 28>
List of 24 characters
Teri Bauer 24 character Leslie Hope as Teri Bauer First appearance Day 1 -- Episode 1 Last appearance Day 1 -- Episode 24 Portrayed by Leslie Hope Days
Information Spouse (s) Jack Bauer Children Kim Bauer
</item 28>

<item 29>
Once Upon a Time in Venice
Bruce Willis as Steve Ford, a Los Angeles private detective whose dog is stolen by a gang. Jason Momoa as Spyder, a drug lord who forces Steve to do some jobs
for the safety of his dog. John Goodman as Dave Phillips, Steve's best friend. Thomas Middleditch as John, an assistant in his operation to Steve. Famke Janssen
as Katey Ford, Steve's sister - in - law. Adam Goldberg as Lou the Jew, a real estate developer Elisabeth Röhm as Anne Phillips, Dave's ex Stephanie Sigman as
Lupe, Spyder's girlfriend. Wood Harris as Prince Christopher McDonald as Mr. Carter Adrian Martinez as Tino, the owner of a local pizza store who wants to help
Steve. Kal Penn as Rajeesh, a grocery store clerk. Ken Davitian as Yuri Victor Ortiz as Chewy Emily Robinson as Taylor Ralph Garman as Bum Ron Funches as Mocha
Jessica Gomes as Nola
</item 29>

<item 30>
Pretty in Pink
Molly Ringwald as Andie Walsh Harry Dean Stanton as Jack Walsh Jon Cryer as Philip F. ``Duckie ''Dale Annie Potts as Iona James Spader as Steff McKee Andrew
McCarthy as Blane McDonough Kate Vernon as Benny Hanson Andrew Dice Clay as Bouncer Kristy Swanson as Duckette Alexa Kenin as Jena Hoeman Dweezil Zappa as Simon
Gina Gershon as Trombley
</item 30>

<item 31>
Hank Schrader
Hank visits Saul's bodyguard Huell (Lavell Crawford) and manipulates him into believing that Walt has put a hit on him. Huell confesses that he and his partner
Kuby (Bill Burr) helped move Walt's money from a storage unit with a rental van, but that he does not know where Walt hid it. Hank then checks with the rental
company to learn that the van no longer has GPS. Hoping to learn the money's whereabouts, Hank and Jesse devise a plan to trick Walt. Jesse calls Walt claiming
that he has found the money and threatens to burn it if he does n't meet with him. Hank and Jesse follow Walt to the money's location via the cell phone signal.
Upon seeing that nobody is there, Walt realizes that Jesse has tricked him and calls his associate Jack Welker (Michael Bowen), telling him to bring his gang of
neo-Nazis to kill Jesse. He calls off the hit when he sees Hank and Gomez are accompanying Jesse. Walt gives himself up and lets Hank arrest him. When Jack's
crew arrive, a gunfight erupts in which Gomez is killed and Hank is wounded.
</item 31>

<item 32>
List of How I Met Your Mother characters
Played by Wayne Brady, James is Barney's gay African - American half - brother; they are very alike and act as each other's ``wingmen ''. This changes when
James meets Tom, his future husband. Barney tries to stop his brother from marrying but changes his mind when he learns that they are adopting a baby. James
marries Tom and they have a son named Eli. In the season 6 episode`` Cleaning House,'' James finds out his father is Sam Gibbs after he and Barney discover an
unsent letter that their mother Loretta addressed to him. At the end of ``The Rebound Girl '', it is revealed that James and Tom have adopted an infant daughter
named Sadie. In`` Coming Back'', James announces that he is getting a divorce after Tom discovered him cheating. Robin wins James' wedding ring in ``The Poker
Game ''and refuses to give it back because James has been saying that she and Barney should not get married. Barney initially stands by his brother, but then
realizes that James' selfishness is what caused his own marriage to fail.
</item 32>

<item 33>
Dale Horvath
Dale Horvath is a fictional character from the comic book series The Walking Dead and is portrayed by Jeffrey DeMunn in the American television series of the
same name. The character's death in the latter half of the second season of the show marks a significant departure from the comics, where Dale survived much
longer. In both media, he is shown to be the group's primary moral center.
</item 33>

<item 34>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 34>

<item 35>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 35>

<item 36>
The 6th Day
The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and
Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman,
and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the
Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
</item 36>

<item 37>
List of American Dad! characters
Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self. This facet of his personality is hinted at when he helps Snot
and Toshi beat up a drugged Steve and screams that they should kill Steve's whole family. Barry describes his parents as ignorant and implies that they engage
in bondage sex play and smoke pot. Other statements about his parents imply that they abuse him or are negligent, making him sleep in their basement and often
forgetting he is their son (and that they even have a son).
</item 37>

<item 38>
The Handmaid's Tale (TV series)
The Handmaid's Tale is an American web television series created by Bruce Miller, based on the 1985 novel of the same name by Margaret Atwood. It was ordered by
streaming service Hulu with a straight - to - series order of 10 episodes, with the production beginning in late 2016. The plot follows a dystopian future
following a Second American Civil War where women, called ``Handmaids '', are forced into sexual and child - bearing servitude.
</item 38>

<item 39>
Madison James
Madison James Days of our Lives character Portrayed by Sarah Joy Brown Duration 2011 -- 12 First appearance October 4, 2011 (2011 - 10 - 04) Last appearance
August 15, 2012 (2012 - 08 - 15) Created by Marlene Clark Poulter and Darrell Ray Thomas, Jr. Introduced by Ken Corday, Noel Maxam and Greg Meng Classification
Former, regular Profile Other names Madison McEntyre Occupation CEO of Mad World Cosmetics Residence Deceased show Family Siblings Becky (sister) Spouse Ian
McAllister
</item 39>

<item 40>
Negan
Negan The Walking Dead character Negan in the comics (left), and as portrayed by Jeffrey Dean Morgan (right) in the television series First appearance Comic:
``Issue # 100 ''(2012) Television:`` Last Day on Earth'' (2016) Video game: Tekken 7 (2018) Created by Robert Kirkman Charlie Adlard Portrayed by Jeffrey Dean
Morgan Information Occupation Saviors Leader Spouse (s) Lucille Significant other (s) Sherry Amber several unnamed wives
</item 40>

<item 41>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 41>

<item 42>
Linda Evans
Linda Evans (born Linda Evenstad on November 18, 1942), is an American actress known primarily for her roles on television. In the 1960s, she gained notice for
playing Audra Barkley, the daughter of Victoria Barkley (played by Barbara Stanwyck) in the Western television series, The Big Valley (1965 -- 1969). However,
she is most prominently known for the role of Krystle Carrington, the devoted wife of Blake Carrington (played by John Forsythe) in the 1980s ABC prime time
soap opera Dynasty, a role she played from 1981 to 1989.
</item 42>

<item 43>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 43>

<item 44>
Guy Williams (actor)
Guy Williams played Professor John Robinson, expert in astrophysics and geology, who commanded the mission of the Jupiter 2 spaceship, taking his family in a
voyage to colonize the Alpha Centauri star system.
</item 44>

<item 45>
Brandon Walker
Brandon Walker is a fictional character on the NBC soap opera Days of Our Lives. He was played by Matt Cedeño from 1999 to 2003 and again in 2004 and 2005. He
is Nicole and Taylor Walker's half - brother. His mother Fay Walker had an affair with Commander Abe Carver while she was married to Paul Mendez.
</item 45>

<item 46>
American Psycho 2
American Psycho 2 (also known as American Psycho II: All American Girl) is a 2002 American black comedy horror film and a stand-alone sequel to Mary Harron's
2000 film adaptation of "American Psycho". It is directed by Morgan J. Freeman and stars Mila Kunis as Rachael Newman, a driven criminology student who is drawn
to murder. The film also features William Shatner as her professor.
</item 46>

<item 47>
Milady de Winter
Milady de Winter, often referred to as simply Milady, is a fictional character in the novel "The Three Musketeers" (1844) by Alexandre Dumas, père, set in 1625
France. She is a spy for Cardinal Richelieu and is one of the dominant antagonists of the story. Her role in the first part of the book is to seduce the English
Prime Minister, the Duke of Buckingham, who is also the secret lover of Queen Anne of France. Hoping to blackmail the Queen, Richelieu orders Milady to steal
two diamonds from a set of matched studs given to Buckingham by the Queen, which were a gift to her from her husband, King Louis XIII. Thwarted by d'Artagnan
and the other musketeers, Milady's opposition of d'Artagnan carries much of the second half of the novel.
</item 47>

<item 48>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 48>

<item 49>
A (Pretty Little Liars)
After the revelation of Mona Vanderwaal as the first and original ``A '', she began receiving visits from someone, known as Red Coat, who offered her a
partnership and together they built up the`` A-Team''. The team had many members but disbanded after the season three finale and Big A began working with a
single ally. The identity of the second ``A '', Red Coat, and the leader of the`` A-Team'' was revealed to be CeCe Drake, while her ally that donned the Black
Widow and other Red Coat disguise was revealed to be Sara Harvey. Five years later, a new mysterious entity arises and begins using Emojis to communicate but
later baptizes themselves as ``A.D. '', while the Liars refer to the anonymous figure as Uber A. Then, in the Series Finale,`` A.D.'' reveals themselves to be
Alex Drake, the twin sister of Spencer.
</item 49>

<item 50>
The Wolverine (film)
Meanwhile, Yukio arrives and kills Dr. Green. As Logan fights the Silver Samurai. The Silver Samurai severs Logan's adamantium claws and begins to extract
Logan's healing abilities through his bone marrow, revealing himself to be Ichirō, who had faked his death. Ichirō regains his youth, but Mariko intervenes and
stabs Ichirō with Logan's severed claws. Logan regenerates his bone claws and kills Ichirō. Logan collapses and has one final hallucination of Jean, in which he
decides to finally let her go. Mariko becomes CEO of Yashida Industries and bids farewell to Logan as he prepares to leave Japan. Yukio vows to stay by Logan's
side as his bodyguard, and they depart to places unknown.
</item 50>

<item 51>
Temperance "Bones" Brennan
Brennan is best friends with her coworker, Angela, saying in the 6th - season premiere she loves Angela ``like a sister ''and is going to be an aunt to Hodgins'
and Angela's newborn child. It is revealed at the end of the season six finale`` The Change in the Game'' that Brennan is pregnant and the father is Booth.
</item 51>

<item 52>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 52>

<item 53>
Conan the Barbarian (1982 film)
Schwarzenegger performed most of his own stunts, and two types of swords, costing $10,000 each, were forged for his character. The editing process took over a
year and several violent scenes were cut.
</item 53>

<item 54>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 54>

<item 55>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 55>

<item 56>
Colleen Ballinger
Ballinger then purchased a new home in Encino, California. Ballinger met actor Erik Stocklin in 2016 when she cast him to play Miranda's love interest in Haters
Back Off. The couple began dating by early 2018 and confirmed the relationship publicly in June 2018. Later the same month, Ballinger announced that she and
Stocklin are engaged and expecting their first child.
</item 56>

<item 57>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 57>

<item 58>
Marcus Álvarez
Marcus Álvarez is a fictional character on the FX television series Sons of Anarchy and its spinoff Mayans MC, played by Emilio Rivera. He initially serves as
an antagonist on the show but gradually comes to a less hostile relation with the Sons of Anarchy. He is the leader of the Mayans, a Mexican - American outlaw
motorcycle club.
</item 58>

<item 59>
True Grit (1969 film)
Frank Ross (John Pickard) is murdered by his hired hand, Tom Chaney (Jeff Corey). Ross's young daughter, Mattie (Kim Darby), travels to Fort Smith, Arkansas,
where she hires aging U.S. Marshal Reuben ``Rooster ''J. Cogburn (John Wayne) to bring Chaney in, raising his fee by shrewdly horse trading with Colonel
Stonehill (Strother Martin). Mattie has heard that Cogburn has`` true grit.'' She gives him a payment to track and capture Chaney, who has taken up with outlaw
``Lucky ''Ned Pepper (Robert Duvall) in Indian Territory (modern - day Oklahoma).
</item 59>

<item 60>
List of American Dad! characters
Barry Robinson (voiced by Eddie Kaye Thomas for the normal voice, Craig Ferguson for the evil voice) -- Steve's morbidly obese friend, who has an inarticulate,
strident, and sloppy vocal quality. Stan disdains Barry, often impulsively yelling insults at him about his weight without even knowing why. Like Snot, Barry
can speak Klingon and seems to be able to read Quenya. Barry apparently has a fetish for Miss Piggy. His borderline mentally retarded and innocent personality
is the result of powerful anti-psychotic pills. In ``one episode ''after stopping his medication regimen, Barry turns into a deranged and demonic mastermind,
speaking in a low - pitched voice`` like Gary Oldman'', framing Steve for the destruction of Stan's beloved commemorative plates. Barry did this in an attempt
to replace Steve within his immediate family. Barry's madness grows worse over the episode, culminating with him trying to eliminate everyone that might get
between himself and Stan. Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self.
</item 60>

<item 61>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 61>

<item 62>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 62>

<item 63>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 63>

<item 64>
The Fate of the Furious
Tego Calderón and Don Omar reprise their roles from previous films as Tego Leo and Rico Santos, former members of Dom's team from the Dominican Republic and Rio
de Janeiro, respectively. Luke Evans reprises his role from Fast & Furious 6 (2013) as Owen Shaw, Deckard's younger brother and a former Special Air Service
(SAS) soldier who formerly opposed Dom's team in Europe, and who helps his brother in rescuing Dom's son. Kristofer Hivju appears as Connor Rhodes, Cipher's
enforcer and right - hand man. Helen Mirren makes an uncredited cameo appearance as Magdalene Shaw, the mother of Deckard and Owen Shaw.
</item 64>

<item 65>
Adewale Akinnuoye-Agbaje
Adewale Akinnuoye - Agbaje (/ ˌædeɪˈwɑːleɪ ˌækɪˈnuː. eɪ ɑː ɡˈbɑːdʒeɪ /; born 22 August 1967) is an English actor and former fashion model. He is best known for
his roles as Lock - Nah in The Mummy Returns, Nykwana Wombosi in The Bourne Identity, Mr. Eko on Lost, and Simon Adebisi on Oz. His more recent roles include
Malko in the fifth season of the HBO series Game of Thrones, providing the voice to the title character on the animated series Major Lazer, Dave Duerson in the
NFL biopic drama Concussion, and Killer Croc in Suicide Squad.
</item 65>

<item 66>
Jaime Murray
Jaime Murray (born 21 July 1976) is an English actress, known for playing Stacie Monroe in the BBC series Hustle and Lila West in the Showtime series Dexter.
She is also known for her recurring roles as Gaia in the Starz miniseries Spartacus: Gods of the Arena, as Olivia Charles in The CW series Ringer, as Helena G.
Wells in the Syfy series Warehouse 13, as Stahma Tarr in the Syfy series Defiance, and as the Black Fairy in Once Upon a Time.
</item 66>

<item 67>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 67>

<item 68>
Andy Barclay
Andy Barclay Child's Play character Andy in Child's Play 2 First appearance Child's Play Created by Don Mancini Portrayed by Alex Vincent (1 - 2, 6 - 7) Justin
Whalin (3) Information Full name Andrew William Barclay Gender Male Family Karen Barclay (mother) Mr. Barclay (deceased father) Michael Norris (stepfather) Kyle
(foster sister) Phil Simpson (deceased foster father) Joanne Simpson (deceased foster mother) Nationality American
</item 68>

<item 69>
John "Hannibal" Smith
Colonel John ``Hannibal ''Smith, played by George Peppard, is a fictional character and one of the four protagonists of the 1980s action - adventure television
series The A-Team. The producers originally had James Coburn in mind to play the part of Hannibal, but it eventually ended up going to Peppard.
</item 69>

<item 70>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 70>

<item 71>
Alyson Hannigan
Hannigan was born in Washington, D.C., the only child of Emilie (Posner) Haas, a real estate agent, and Alan Hannigan, a Teamsters trucker. Her father is of
Irish ancestry and her mother is Jewish.
</item 71>

<item 72>
San Andreas (film)
On May 28, Will Yun Lee joined the cast to play Dr. Kim Park, the co-director of the Caltech Seismology Lab in the film. On June 11, Australian singer and
actress Kylie Minogue joined the film to play Gruffudd's sister.
</item 72>

<item 73>
You Asked for It
On the show, viewers were asked to send in postcards describing something that they wanted to see on television, such as the reenactment of William Tell
shooting an apple off his son's head. (1950 US national archery champion Stan Overby performed the feat, shooting an apple off his assistant's head.)
</item 73>

<item 74>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 74>

<item 75>
Rachael MacFarlane
Rachael Ann MacFarlane Laudiero (born March 21, 1976) is an American voice actress and singer best known as the voice of character Hayley Smith on the animated
television show American Dad!, which was co-created by her older brother Seth MacFarlane. She also voiced Supreme Leader Numbuh 362 in Codename: Kids Next Door
and Kate Lockwell in Starcraft II.
</item 75>

<item 76>
Daniel Goddard (actor)
Daniel Richard Goddard (born 28 August 1971) is an Australian model and actor. He is known for his starring role as Dar on the syndicated action drama
BeastMaster, based on the 1982 film The Beastmaster, and for playing Cane Ashby on the CBS daytime soap opera The Young and the Restless since 2007.
</item 76>

<item 77>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 77>

<item 78>
Amy McKenzie
Amy McKenzie (born August 2, 1959 in Appleton, Wisconsin) is an American producer, director, and actress. She is one of the founders of the New Age Vaudeville
theatre company and the Third Avenue Playhouse.
</item 78>

<item 79>
Ann Perkins
Ann Perkins Parks and Recreation character First appearance ``Pilot ''Last appearance`` Ann and Chris'' (regular) ``One Last Ride ''(guest appearance) Portrayed
by Rashida Jones Information Occupation Nurse Health Department Public Relations Director of Pawnee, Indiana Spouse (s) Chris Traeger Children Oliver Perkins -
Traeger Leslie Perkins - Traeger
</item 79>

<item 80>
The Machine Gunners
The Machine Gunners is a children's historical novel by Robert Westall, published by Macmillan in 1975. Set in northeastern England shortly after the Battle of
Britain (February 1941), it features children who find a crashed German aircraft with a machine gun and ammunition; they build a fortress and capture and
imprison a German gunner. The author also wrote a play based on the book, and others have adapted it for television and radio. A sequel, "Fathom Five", set two
years later, was published in 1979.
</item 80>

<item 81>
George Wickham
George Wickham Gender Male Occupation Officer in Colonel Forster's regiment. Income Less than 100 pounds a year. Family Spouse (s) Lydia Bennet Romantic
interest (s) Georgiana Darcy Elizabeth Bennet Mary King
</item 81>

<item 82>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 82>

<item 83>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 83>

<item 84>
Denel 35mm Dual Purpose Gun
The Denel 35mm Dual Purpose Gun (35DPG) is a close-in weapon system (CIWS) for warships built in South Africa by Denel Land Systems. It is currently in service
on the Valour class frigates of the South African Navy.
</item 84>

<item 85>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 85>

<item 86>
Beth Greene
Beth Greene is a fictional character from the American horror drama television series The Walking Dead, created by season two showrunner Glen Mazzara, and
portrayed by Emily Kinney. She is the daughter of veterinarian and farmer Hershel Greene and the younger half - sister of Maggie. The character has no specific
counterpart in the comic book series on which the show is based.
</item 86>

<item 87>
Terminator (character)
Cyberdyne Systems Series T-800 / T-850 Model 101, or "The Terminator", is a fictional character from the "Terminator" franchise portrayed by both Arnold
Schwarzenegger and numerous actor stand-ins digitally overlaid with Schwarzenegger's likeness. The Terminator itself is part of a series of machines created by
Skynet for infiltration-based assassination missions, and while an android for its appearance resembling a human, it is described as a cybernetic organism
consisting of living tissue over a robotic endoskeleton.
</item 87>

<item 88>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 88>

<item 89>
Bad Moms
Amy Mitchell (Mila Kunis) is a married woman in the Chicago suburbs with two children, Jane (Oona Laurence) and Dylan (Emjay Anthony), who feels overworked and
overcommitted. She works as a sales rep for a ``hip ''coffee company, prepares healthful, hand - packed lunches for her children, does most of their homework,
goes to all of their extracurricular activities, and is active in her school's PTA, run by the domineering Gwendolyn James (Christina Applegate) and her
cronies, Stacy (Jada Pinkett Smith) and Vicky (Annie Mumolo). When she catches her husband Mike (David Walton) cheating on her with a camgirl, Amy kicks him out
and attempts to keep everything together.
</item 89>

<item 90>
Bodyguard (British TV series)
Bodyguard Genre Drama Political thriller Created by Jed Mercurio Written by Jed Mercurio Directed by Thomas Vincent John Strickland Starring Richard Madden
Keeley Hawes Composer (s) Ruth Barrett Ruskin Williamson Country of origin United Kingdom Original language (s) English No. of series No. of episodes 6 (list of
episodes) Production Executive producer (s) Simon Heath Jed Mercurio Elizabeth Kilgarriff Producer (s) Priscilla Parish Eric Coulter Production location (s)
London, UK Cinematography John Lee Editor (s) Steve Singleton (ep 1 -- 3) Andrew John McClelland (ep 4 -- 6) Running time 56 -- 75 minutes Production company
(s) World Productions Distributor ITV Studios Global Entertainment Release Original network BBC One Picture format 1080i Audio format Stereo Original release 26
August 2018 (2018 - 08 - 26) -- present External links BBC Website Production website
</item 90>

<item 91>
List of Ghost Whisperer characters
Jim Clancy, played by David Conrad is Melinda's (Jennifer Love Hewitt) husband. He is the only cast member other than Hewitt to appear in every episode.
</item 91>

<item 92>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 92>

<item 93>
Daniel Goddard (actor)
Daniel Richard Goddard (born 28 August 1971) is an Australian model and an actor. He is known for his starring role as Dar on the syndicated action drama
BeastMaster, based on the 1982 film The Beastmaster, and for playing Cane Ashby on the CBS daytime soap opera The Young and the Restless since 2007.
</item 93>

<item 94>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 94>

<item 95>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 95>

<item 96>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 96>

<item 97>
Hank Voight
In ``Start Digging '', Hank is offered a meritorious promotion to Lieutenant by Commander Emma Crowley (Barbara Eve Harris) and the CPD brass as part of the new
Chicago Police Superintendent's reorganization of the department that includes getting officers like him off the streets. However, before Hank could either
accept or decline the promotion, his son Justin was assaulted and later died of his injuries, causing Hank to go on a revenge mission using whatever means
necessary to find Justin's murderer. He takes the murderer to the silos, he makes him dig a hole and then kills him.
</item 97>

<item 98>
Wayne Dehart
Wayne Dehart is an American actor of film and television who has been onscreen since the 1980s. He has appeared in such films as "RoboCop 2", "A Perfect World"
and "Looper" and such television programs as "Walker, Texas Ranger", "Prison Break" and "Breaking Bad" (episode "Blood Money").
</item 98>

<item 99>
List of Little House on the Prairie characters
Name Seasons No. of episodes Portrayer Character summary Almanzo Wilder 6 -- 9 65 Dean Butler Farmer; Laura's husband (season 7); Rose's father; Nicknamed
``Manly ''by Laura Adam Kendall 4 -- 8 35 Linwood Boomer Teacher of the blind; Mary's husband (season 5) Adam Kendall Jr. 6 Unknown Adam and Mary's son; dies in
fire with Alice Garvey Jenny Wilder 9 18 Shannen Doherty Almanzo's niece, whom he gets custody of after his brother / her father Royal dies Rose Wilder 8 -- 9
17 Jennifer and Michele Steffin Almanzo and Laura's daughter Eliza Jane Wilder 6 -- 8 14 Lucy Lee Flippin Teacher; Almanzo's older sister
</item 99>

<item 100>
Thompson submachine gun
The Thompson submachine gun is an American submachine gun invented by John T. Thompson in 1918 which became infamous during the Prohibition era, being a
signature weapon of various crime syndicates in the United States. It was a common sight in the media of the time, being used by both law enforcement officers
and criminals. The Thompson submachine gun was also known informally as the "Tommy Gun", "Tôm Sông", "Annihilator", "Chicago Typewriter", "Chicago Submachine",
"Chicago Piano", "Chicago Style", "Chicago Organ Grinder", "Trench Broom", "Trench Sweeper", "Drum Gun","The Chopper", and simply "The Thompson".
</item 100>
=== END ITEM id=b18d7623269f98a1 ===
