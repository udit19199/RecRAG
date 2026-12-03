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

This file has 7 items.

=== ITEM id=8a007f2f611b72ff ===
Gold sentences and facts:
Sentence 0: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 0.0: The word "Slavs" was used in the national anthem of the Slovak Republic from 1939 to 1945.
  Fact 0.1: The word "Slavs" was used in the national anthem of Yugoslavia from 1943 to 1992.
  Fact 0.2: The word "Slavs" was used in the national anthem of the Federal Republic of Yugoslavia from 1992 to 2003.
  Fact 0.3: The word "Slavs" was used in the national anthem of Serbia and Montenegro, later, from 2003 to 2006.
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice.
  Fact 1.1: Tito's offer applied if Dubček needed help in facing down the Soviets.
  Fact 1.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 1.3: Tito removed the generals in the aftermath of the invasion of Czechoslovakia.
  Fact 1.4: Tito removed the generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 2.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 2.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 2.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President.
  Fact 2.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 2.4: As National Guardsmen, soldiers are under the authority of the governor of their state or territory.
  Fact 2.5: When activated, National Guard soldiers serve as a reserve of the U.S. Army under the authority of the President.
Sentence 3: Ivo Werner (born 19 August 1960) is a former professional tennis player originally from Czechoslovakia who competed for both his native country as well as West Germany. Werner, who is now a tennis coach, immigrated to West Germany in 1982 and got citizenship two years later.
  Fact 3.0: Ivo Werner was born on 19 August 1960.
  Fact 3.1: Ivo Werner is a former professional tennis player.
  Fact 3.2: Ivo Werner was originally from Czechoslovakia.
  Fact 3.3: Ivo Werner competed for both Czechoslovakia and West Germany.
  Fact 3.4: Ivo Werner is now a tennis coach.
  Fact 3.5: Ivo Werner immigrated to West Germany in 1982.
  Fact 3.6: Ivo Werner got citizenship two years later.

Retrieved items:
<item 1>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 1>

<item 2>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 2>

<item 3>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 3>

<item 4>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 4>

<item 5>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 5>

<item 6>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 6>

<item 7>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 7>

<item 8>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 8>

<item 9>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 9>

<item 10>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 10>
=== END ITEM id=8a007f2f611b72ff ===

=== ITEM id=d0c81089d5463686 ===
Gold sentences and facts:
Sentence 0: The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had never previously been on mechanical bull. There were no problems during warm-ups, but the man operating the bull during the video shoot programmed it to go faster, causing Knowles to fall off when she tried to perform tricks such as lifting up her foot, leaning back and turning around. To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second (see frame rate) and Knowles sang twice as quickly, but it wasn't until 4:00 am that they completed work.
  Fact 0.0: The music video for 'Suga Mama' was released to British music channels in April 2007.
  Fact 0.1: The 'Suga Mama' video was shot in black-and-white.
  Fact 0.2: The 'Suga Mama' video was co-directed by Melina Matsoukas alongside Knowles.
  Fact 0.3: The 'Suga Mama' video was made for the B'Day Anthology Video Album.
  Fact 0.4: The B'Day Anthology Video Album was released in April 2007.
  Fact 0.5: 'Suga Mama' was one of eight videos shot in two weeks for the B'Day Anthology Video Album.
  Fact 0.6: The 'Suga Mama' video begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar.
  Fact 0.7: In the 'Suga Mama' video, Knowles gets up and begins to pole dance.
  Fact 0.8: The rest of the 'Suga Mama' video shows Knowles dancing on top of a sugar cube.
  Fact 0.9: The rest of the 'Suga Mama' video shows Knowles dancing with backing dancers whose faces are partially concealed.
  Fact 0.10: The rest of the 'Suga Mama' video shows Knowles lying in a circle of light.
  Fact 0.11: The rest of the 'Suga Mama' video shows Knowles riding a mechanical bull.
  Fact 0.12: Knowles said she is meant to 'slowly become a woman' during the video.
  Fact 0.13: Knowles said, 'Well, a sexier woman – I'm always a woman.'
  Fact 0.14: Knowles rehearsed the pole dancing using two ballet bars.
  Fact 0.15: After rehearsing with two ballet bars, it was decided to add a pole above Knowles's head to form an arc.
  Fact 0.16: Knowles is from Texas.
  Fact 0.17: Knowles had never previously been on a mechanical bull.
  Fact 0.18: There were no problems during warm-ups on the mechanical bull.
  Fact 0.19: The man operating the bull during the video shoot programmed it to go faster.
  Fact 0.20: Knowles fell off the bull when she tried to perform tricks such as lifting up her foot, leaning back and turning around.
  Fact 0.21: To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second.
  Fact 0.22: Knowles sang twice as quickly to minimize the time she spent on the bull.
  Fact 0.23: The video shoot's work was not completed until 4:00 am.
Sentence 1: Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of Jimi Hendrix covers.
  Fact 1.0: Live from Austin, TX is Eric Johnson's first live album.
  Fact 1.1: Live from Austin, TX was released in November 2005.
  Fact 1.2: Live from Austin, TX showcases Johnson's seminal 1988 performance at 'Austin City Limits'.
  Fact 1.3: The performance on Live from Austin, TX includes a number of songs from 'Ah Via Musicom'.
  Fact 1.4: 'Ah Via Musicom' was the album that a few years later would launch Johnson to fame.
  Fact 1.5: The performance on Live from Austin, TX includes a pair of Jimi Hendrix covers.
Sentence 2: The recorded history of Austin, Texas, began in the 1830s when Anglo - American settlers arrived in Central Texas. In 1837 settlers founded the village of Waterloo on the banks of the Colorado River, the first permanent settlement in the area. By 1839, Waterloo would adopt the name Austin and become the capital of the Republic of Texas.
  Fact 2.0: The recorded history of Austin, Texas, began in the 1830s when Anglo-American settlers arrived in Central Texas.
  Fact 2.1: In 1837 settlers founded the village of Waterloo on the banks of the Colorado River.
  Fact 2.2: Waterloo was the first permanent settlement in the area.
  Fact 2.3: By 1839, Waterloo adopted the name Austin.
  Fact 2.4: By 1839, Austin had become the capital of the Republic of Texas.
Sentence 3: Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain" written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
  Fact 3.0: Live And Beyond is the first live album by Eric Johnson's side-project Alien Love Child.
  Fact 3.1: Live And Beyond was recorded in 2000 in Texas.
  Fact 3.2: Live And Beyond features Chris Maresh on bass guitar.
  Fact 3.3: Live And Beyond features Bill Maddox on drums.
  Fact 3.4: Live And Beyond features guest vocals by Malford Milligan.
  Fact 3.5: Live And Beyond features one studio recorded track, 'World of Trouble'.
  Fact 3.6: The song 'Rain', written by Chris Maresh, was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.

Retrieved items:
<item 1>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 1>

<item 2>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 2>

<item 3>
Tennessee
The state of Tennessee is rooted in the Watauga Association, a 1772 frontier pact generally regarded as the first constitutional government west of the
Appalachians. What is now Tennessee was initially part of North Carolina, and later part of the Southwest Territory. Tennessee was admitted to the Union as the
16th state on June 1, 1796. Tennessee was the last state to leave the Union and join the Confederacy at the outbreak of the U.S. Civil War in 1861. Occupied by
Union forces from 1862, it was the first state to be readmitted to the Union at the end of the war.
</item 3>

<item 4>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 4>

<item 5>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 5>

<item 6>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 6>

<item 7>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 7>

<item 8>
Tennessee
Tennessee is known as the "Volunteer State", a nickname some claimed was earned during the War of 1812 because of the prominent role played by volunteer
soldiers from Tennessee, especially during the Battle of New Orleans. Other sources differ on the origin of the state nickname; according to the Columbia
Encyclopedia, the name refers to volunteers for the Mexican–American War. This explanation is more likely, because President Polk's call for 2,600 nationwide
volunteers at the beginning of the Mexican-American War resulted in 30,000 volunteers from Tennessee alone, largely in response to the death of Davy Crockett
and appeals by former Tennessee Governor and now Texas politician, Sam Houston.
</item 8>

<item 9>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 9>

<item 10>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 10>
=== END ITEM id=d0c81089d5463686 ===

=== ITEM id=8a9184d7830496b7 ===
Gold sentences and facts:
Sentence 0: In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time. The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350 to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77 killed 50,000 in Venice, almost a third of the population. Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
  Fact 0.0: In 1466, perhaps 40,000 people died of the plague in Paris.
  Fact 0.1: During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
  Fact 0.2: The Black Death ravaged Europe for three years before it continued on into Russia.
  Fact 0.3: The plague was present somewhere in Russia 25 times between 1350 and 1490.
  Fact 0.4: Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665.
  Fact 0.5: The London plague epidemics reduced London's population by 10 to 30% during those years.
  Fact 0.6: Over 10% of Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664.
  Fact 0.7: Plague occurred in Venice 22 times between 1361 and 1528.
  Fact 0.8: The plague of 1576–77 killed 50,000 people in Venice, almost a third of the population.
  Fact 0.9: Late outbreaks in central Europe included the Italian Plague of 1629–1631.
  Fact 0.10: The Italian Plague of 1629–1631 is associated with troop movements during the Thirty Years' War.
  Fact 0.11: Late outbreaks in central Europe included the Great Plague of Vienna in 1679.
  Fact 0.12: Over 60% of Norway's population died in 1348–50.
  Fact 0.13: The last plague outbreak ravaged Oslo in 1654.
Sentence 1: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 1.0: Orlando furioso RV 819 is a three-act opera.
  Fact 1.1: Orlando furioso RV 819 was staged at Teatro San Angelo, Venice, in 1714.
  Fact 1.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 1.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 1.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 1.5: Vivaldi and his father's 'impresa' staged Ristori's Orlando furioso very successfully in 1713.
  Fact 1.6: Music from Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 1.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera an RV number.
  Fact 1.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 1.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 2: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
  Fact 2.0: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo.
  Fact 2.1: The words of Gloria in excelsis Deo date probably from the 4th Century.
  Fact 2.2: Gloria in excelsis Deo is an integral part of the Ordinary of the Mass.
  Fact 2.3: Two Vivaldi settings of Gloria in excelsis Deo survive: RV 588 and RV 589.
  Fact 2.4: A third Vivaldi setting of Gloria in excelsis Deo, RV 590, is mentioned only in the Kreuzherren catalogue.
  Fact 2.5: RV 590 is presumed lost.
  Fact 2.6: The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi.
  Fact 2.7: The RV 589 Gloria was probably written at about the same time as the RV 588.
  Fact 2.8: The RV 589 Gloria was possibly written in 1715.

Retrieved items:
<item 1>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 1>

<item 2>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 2>

<item 3>
Gloria (Vivaldi)
Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part
of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589
Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
</item 3>

<item 4>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 4>

<item 5>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 5>

<item 6>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 6>

<item 7>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 7>

<item 8>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 8>

<item 9>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 9>

<item 10>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 10>
=== END ITEM id=8a9184d7830496b7 ===

=== ITEM id=b17893f2f8b22a2b ===
Gold sentences and facts:
Sentence 0: Gagosian is a contemporary art gallery owned and directed by Larry Gagosian. The gallery exhibits some of the most influential artists of the 20th and 21st centuries. There are 16 gallery spaces: five in New York; three in London; two in Paris; one each in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
  Fact 0.0: Gagosian is a contemporary art gallery.
  Fact 0.1: Gagosian is owned and directed by Larry Gagosian.
  Fact 0.2: The Gagosian gallery exhibits some of the most influential artists of the 20th and 21st centuries.
  Fact 0.3: There are 16 Gagosian gallery spaces.
  Fact 0.4: Five Gagosian gallery spaces are in New York.
  Fact 0.5: Three Gagosian gallery spaces are in London.
  Fact 0.6: Two Gagosian gallery spaces are in Paris.
  Fact 0.7: One Gagosian gallery space each is in Basel, Beverly Hills, San Francisco, Rome, Athens, Geneva and Hong Kong.
Sentence 1: The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray with the shortened title "The Final Testament".
  Fact 1.0: The Final Testament of the Holy Bible is a novel written by James Frey.
  Fact 1.1: The Final Testament of the Holy Bible was published by Gagosian Gallery in 2011.
  Fact 1.2: The book is published in the UK by John Murray.
  Fact 1.3: The UK edition has the shortened title "The Final Testament".

Retrieved items:
<item 1>
New International Version
The New International Version (NIV) is an English translation of the Bible first published in 1978 by Biblica (formerly the International Bible Society). The
NIV was published to meet the need for a modern translation done by Bible scholars using the earliest, highest quality manuscripts available. Of equal
importance was that the Bible be expressed in broadly understood modern English.
</item 1>

<item 2>
Johannes Schüssler
The first edition of any of the works of Josephus consists of the fourth-century Latin translation of The Jewish War ascribed to Rufinus, and the sixth-century
translation of the Jewish Antiquities made at the behest of Cassiodorus. Printed only 14 years after Gutenberg's Bible, it is the first dated book of the
printer J. Schüssler in Augsburg.
</item 2>

<item 3>
Pope Paul VI
Paul VI supported the new-found harmony and cooperation with Protestants on so many levels. When Cardinal Augustin Bea went to see him for permission for a
joint Catholic-Protestant translation of the Bible with Protestant Bible societies, the pope walked towards him and exclaimed, "as far as the cooperation with
Bible societies is concerned, I am totally in favour." He issued a formal approval on Pentecost 1967, the feast on which the Holy Spirit descended on the
Christians, overcoming all linguistic difficulties, according to Christian tradition.
</item 3>

<item 4>
Bible translations into English
Early Modern English Bible translations are of between about 1500 and 1800, the period of Early Modern English. This, the first major period of Bible
translation into the English language, began with the introduction of the Tyndale Bible. The first complete edition of his New Testament was in 1526. Tyndale
used the Greek and Hebrew texts of the New Testament (NT) and Old Testament (OT) in addition to Jerome's Latin translation. He was the first translator to use
the printing press -- this enabled the distribution of several thousand copies of his New Testament translation throughout England. Tyndale did not complete his
Old Testament translation. The first printed English translation of the whole bible was produced by Miles Coverdale in 1535, using Tyndale's work together with
his own translations from the Latin Vulgate or German text. After much scholarly debate it is concluded that this was printed in Antwerp and the colophon gives
the date as 4th October 1535. This first edition was adapted by Coverdale for his first ``authorised version '', known as the Great Bible, of 1539.
</item 4>

<item 5>
Bible translations into English
Other early printed versions were the Geneva Bible (1560), notable for being the first Bible divided into verses; the Bishop's Bible (1568), which was an
attempt by Elizabeth I to create a new authorised version; and the Authorized King James Version of 1611.
</item 5>

<item 6>
James Kleist
Kleist joined with Joseph Lilly, C.M., to produce a more modern English translation of the Bible than the Douai Bible then in common usage among Catholics.
Under their editorship the work was laid to produce to the "Kleist-Lilly" translation, published posthumously in 1954, although work was completed by Christmas
1948. It never gained widespread acceptance, though, and was later totally supplanted by the translations produced by the Confraternity of Christian Doctrine,
which culminated in the publication of the New American Bible in 1970.
</item 6>

<item 7>
Humanism
After 1517, when the new invention of printing made these texts widely available, the Dutch humanist Erasmus, who had studied Greek at the Venetian printing
house of Aldus Manutius, began a philological analysis of the Gospels in the spirit of Valla, comparing the Greek originals with their Latin translations with a
view to correcting errors and discrepancies in the latter. Erasmus, along with the French humanist Jacques Lefèvre d'Étaples, began issuing new translations,
laying the groundwork for the Protestant Reformation. Henceforth Renaissance humanism, particularly in the German North, became concerned with religion, while
Italian and French humanism concentrated increasingly on scholarship and philology addressed to a narrow audience of specialists, studiously avoiding topics
that might offend despotic rulers or which might be seen as corrosive of faith. After the Reformation, critical examination of the Bible did not resume until
the advent of the so-called Higher criticism of the 19th-century German Tübingen school.
</item 7>

<item 8>
King James Version
The King James Version (KJV), also known as the King James Bible (KJB) or simply the Authorized Version (AV), is an English translation of the Christian Bible
for the Church of England, begun in 1604 and completed / published in 1611. The books of the King James Version include the 39 books of the Old Testament, an
intertestamental section containing 14 books of the Apocrypha, and the 27 books of the New Testament.
</item 8>

<item 9>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 9>

<item 10>
Protestantism
The use of the phrases as summaries of teaching emerged over time during the Reformation, based on the overarching principle of sola scriptura (by scripture
alone). This idea contains the four main doctrines on the Bible: that its teaching is needed for salvation (necessity); that all the doctrine necessary for
salvation comes from the Bible alone (sufficiency); that everything taught in the Bible is correct (inerrancy); and that, by the Holy Spirit overcoming sin,
believers may read and understand truth from the Bible itself, though understanding is difficult, so the means used to guide individual believers to the true
teaching is often mutual discussion within the church (clarity).
</item 10>

<item 11>
Westminster Abbey
Until the 19th century, Westminster was the third seat of learning in England, after Oxford and Cambridge. It was here that the first third of the King James
Bible Old Testament and the last half of the New Testament were translated. The New English Bible was also put together here in the 20th century. Westminster
suffered minor damage during the Blitz on 15 November 1940.
</item 11>

<item 12>
Christoph Froschauer
Christoph Froschauer (ca. 1490 – 1 April 1564) was the first printer in Zurich, notably for printing the Froschauer Bible, the Zwinglian Bible translation. His
workshop is the nucleus of the Orell Füssli publishing house.
</item 12>

<item 13>
Thomas Harrison (translator)
Thomas Harrison (1555, London – 1631) was an English Puritan scholar, a Vice-Master of Trinity College, Cambridge, and one of the translators for the King James
Version of the Bible.
</item 13>

<item 14>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 14>

<item 15>
Bible translations into English
The first complete Roman Catholic Bible in English was the Douay -- Rheims Bible, of which the New Testament portion was published in Rheims in 1582 and the Old
Testament somewhat later in Douay in Gallicant Flanders. The Old Testament was completed by the time the New Testament was published, but due to extenuating
circumstances and financial issues was not published until nearly three decades later, in two editions, the first released in 1609, and the rest of the OT in
1610. In this version, the seven deuterocanonical books are mingled with the other books, rather than kept separate in an appendix.
</item 15>

<item 16>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 16>

<item 17>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 17>

<item 18>
Biblical apocrypha
Although the term apocrypha had been in use since the 5th century, it was in Luther's Bible of 1534 that the Apocrypha was first published as a separate
intertestamental section. To this date, the Apocrypha is ``included in the lectionaries of Anglican and Lutheran Churches. ''Moreover, the Revised Common
Lectionary, in use by most mainline Protestants including Methodists and Moravians, lists readings from the Apocrypha in the liturgical kalendar, although
alternate Old Testament scripture lessons are provided.
</item 18>

<item 19>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 19>

<item 20>
Bible translations into Greek
The first known translation of the Bible into Greek is called the Septuagint (LXX; 3rd -- 1st centuries BC). The LXX was written in Koine Greek. It contains the
Hebrew Bible translated from Hebrew and Aramaic. It also includes several other documents which are considered to have differing levels of authority by various
Christian churches. Some of these other documents are believed to have been written originally in Greek.
</item 20>
=== END ITEM id=b17893f2f8b22a2b ===

=== ITEM id=b2ce081ff8e0e9fd ===
Gold sentences and facts:
Sentence 0: The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017 Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the Chicago White Stockings and once in 1935.
  Fact 0.0: The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history, at 26 wins.
  Fact 0.1: The second-longest winning streak is 22, by the 2017 Cleveland Indians.
  Fact 0.2: The 2017 Cleveland Indians' 22-game winning streak is still ongoing.
  Fact 0.3: The 2017 Cleveland Indians' 22-game winning streak is the American League record.
  Fact 0.4: The Chicago Cubs franchise has won 21 games in a row twice.
  Fact 0.5: The Chicago Cubs won 21 games in a row once in 1880, when they were the Chicago White Stockings.
  Fact 0.6: The Chicago Cubs won 21 games in a row once in 1935.
Sentence 1: The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders were officially renamed the Yankees in .
  Fact 1.0: The New York Yankees are an American professional baseball team based in the Bronx, New York City.
  Fact 1.1: The New York Yankees compete in Major League Baseball (MLB) as a member club of the American League (AL) East division.
  Fact 1.2: The New York Yankees are one of two major league clubs based in New York City.
  Fact 1.3: The other major league club based in New York City is the National League's New York Mets.
  Fact 1.4: In the season, the club began play in the AL as the Baltimore Orioles.
  Fact 1.5: The Baltimore Orioles of that era had no relation to the modern Baltimore Orioles.
  Fact 1.6: Frank Farrell and Bill Devery purchased the franchise that had ceased operations.
  Fact 1.7: Frank Farrell and Bill Devery moved the franchise to New York City.
  Fact 1.8: Frank Farrell and Bill Devery renamed the club the New York Highlanders.
  Fact 1.9: The Highlanders were officially renamed the Yankees in an unstated year.
Sentence 2: MVP voting takes place before the postseason, but the results are not announced until after the World Series. The BBWAA began by polling three writers in each league city in 1938, reducing that number to two per league city in 1961. The BBWAA does not offer a clear - cut definition of what ``most valuable ''means, instead leaving the judgment to the individual voters.
  Fact 2.0: MVP voting takes place before the postseason.
  Fact 2.1: MVP results are not announced until after the World Series.
  Fact 2.2: The BBWAA began by polling three writers in each league city in 1938.
  Fact 2.3: The BBWAA reduced the number of writers polled to two per league city in 1961.
  Fact 2.4: The BBWAA does not offer a clear-cut definition of what 'most valuable' means.
  Fact 2.5: The BBWAA leaves the judgment of what 'most valuable' means to the individual voters.
Sentence 3: In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19 and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the Cincinnati Reds have appeared in 9 and won 5.
  Fact 3.0: The New York Yankees have played in 40 World Series in the American League and won 27.
  Fact 3.1: The Philadelphia / Kansas City / Oakland Athletics have played in 14 American League World Series and won 9.
  Fact 3.2: The Boston Red Sox have played in 12 World Series and won 8.
  Fact 3.3: The Boston Red Sox's World Series appearances include the first World Series.
  Fact 3.4: The St. Louis Cardinals have appeared in 19 National League World Series and won 11.
  Fact 3.5: The New York / San Francisco Giants have played in 20 National League World Series and won 8.
  Fact 3.6: The Brooklyn / Los Angeles Dodgers have appeared in 18 National League World Series and won 6.
  Fact 3.7: The Cincinnati Reds have appeared in 9 National League World Series and won 5.

Retrieved items:
<item 1>
List of National Basketball Association longest winning streaks
This is a list of the longest winning streaks in National Basketball Association (NBA) history. The list includes streaks that started at the end of one season
and carried over into the following season. There are two lists, streaks that consist entirely of regular - season games and streaks made up of playoff games
only. The Los Angeles Lakers hold the record for the longest winning streak in NBA history. They won 33 straight games in the 1971 -- 72 season, compiling a
season - best 69 -- 13 record and went on to win the NBA Finals. In the 2016 -- 17 season, the Golden State Warriors posted a season - best 67 -- 15 regular -
season record and began the 2017 playoffs with a 15 game win - streak, the most consecutive wins in NBA playoff history. They went on to win the NBA
Championship with a 16 -- 1 (. 941 winning percentage) record, the best playoff record in NBA history.
</item 1>

<item 2>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 21 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 17
Rookie of the Year Award winners, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 2>

<item 3>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 3>

<item 4>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 4>

<item 5>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26 wins. The second - longest winning streak is 22 by the 2017
Cleveland Indians, which is still ongoing and the American League record. The Chicago Cubs franchise has won 21 games twice, once in 1880 when they were the
Chicago White Stockings and once in 1935.
</item 5>

<item 6>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 19 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 6>

<item 7>
World Series
In the American League, the New York Yankees have played in 40 World Series and won 27, the Philadelphia / Kansas City / Oakland Athletics have played in 14 and
won 9, and the Boston Red Sox have played in 12 and won 8, including the first World Series. In the National League, the St. Louis Cardinals have appeared in 19
and won 11, the New York / San Francisco Giants have played in 20 and won 8, the Brooklyn / Los Angeles Dodgers have appeared in 18 and won 6, and the
Cincinnati Reds have appeared in 9 and won 5.
</item 7>

<item 8>
List of Major League Baseball All-Star Games
Eighty - nine Major League Baseball All - Star Games have been played since the inaugural one in 1933. The American League (AL) leads the series with 44
victories; two games ended in ties. The National League (NL) has the longest winning streak of 11 games from 1972 -- 1982; the AL held a 13 - game unbeaten
streak from 1997 -- 2009 (including a tie in 2002). The AL previously dominated from 1933 to 1949, winning 12 of the first 16. The NL dominated from 1950 to
1987, winning 33 of 42 with 1 tie, including a stretch from 1963 to 1982 when they won 19 of 20. Since 1988 the AL has dominated, winning 24 of 31 with one tie.
In 2018 the AL took their first lead in the series since 1963.
</item 8>

<item 9>
Los Angeles Dodgers
The Dodgers as a franchise have won six World Series titles and 22 National League pennants. 11 NL MVP award winners have played for the Dodgers, winning a
total of 13 MVP Awards, Eight Cy Young Award winners have pitched for the Dodgers, winning a total of twelve Cy Young Awards. The team has also produced 18
Rookie of the Year Award winners, twice as many as the next closest team, including four consecutive from 1979 to 1982 and five consecutive from 1992 to 1996.
</item 9>

<item 10>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 10>
=== END ITEM id=b2ce081ff8e0e9fd ===

=== ITEM id=08544b1b669eab95 ===
Gold sentences and facts:
Sentence 0: Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64 systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
  Fact 0.0: Microsoft Hyper-V is codenamed Viridian.
  Fact 0.1: Microsoft Hyper-V was formerly known as Windows Server Virtualization.
  Fact 0.2: Microsoft Hyper-V is a native hypervisor.
  Fact 0.3: Microsoft Hyper-V can create virtual machines on x86-64 systems running Windows.
  Fact 0.4: Starting with Windows 8, Hyper-V superseded Windows Virtual PC.
  Fact 0.5: Hyper-V is the hardware virtualization component of the client editions of Windows NT.
  Fact 0.6: A server computer running Hyper-V can be configured to expose individual virtual machines to one or more networks.
Sentence 1: MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond, Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July 2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
  Fact 1.0: MSNBC is an American news cable and satellite television network.
  Fact 1.1: MSNBC provides news coverage and political commentary from NBC News on current events.
  Fact 1.2: MSNBC is owned by the NBCUniversal News Group.
  Fact 1.3: The NBCUniversal News Group is a unit of the NBCUniversal Television Group division of NBCUniversal.
  Fact 1.4: NBCUniversal is ultimately owned by Comcast.
  Fact 1.5: MSNBC and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit.
  Fact 1.6: The network's name comes from that 1996 partnership.
  Fact 1.7: msnbc.com and MSNBC had the same name.
  Fact 1.8: msnbc.com and MSNBC maintained separate corporate structures.
  Fact 1.9: msnbc.com and MSNBC maintained separate news operations.
  Fact 1.10: msnbc.com was headquartered on the Microsoft campus in Redmond, Washington.
  Fact 1.11: MSNBC operated out of NBC's headquarters in New York City.
  Fact 1.12: Microsoft divested its stakes in the MSNBC channel in 2005.
  Fact 1.13: Microsoft divested its stakes in msnbc.com in July 2012.
  Fact 1.14: The general news site was rebranded as NBCNews.com.
  Fact 1.15: A new msnbc.com was created as the online home of the cable channel.
Sentence 2: The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It is based on her former radio show of the same name. The show debuted on September 8, 2008.
  Fact 2.0: The Rachel Maddow Show is also abbreviated TRMS.
  Fact 2.1: The Rachel Maddow Show is a daily news and opinion television program.
  Fact 2.2: The Rachel Maddow Show airs on MSNBC.
  Fact 2.3: The Rachel Maddow Show runs in the 9:00 pm ET timeslot Monday through Friday.
  Fact 2.4: The Rachel Maddow Show is hosted by Rachel Maddow.
  Fact 2.5: Rachel Maddow gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC.
  Fact 2.6: The Rachel Maddow Show is based on Rachel Maddow's former radio show of the same name.
  Fact 2.7: The Rachel Maddow Show debuted on September 8, 2008.

Retrieved items:
<item 1>
MSNBC
MSNBC is an American news cable and satellite television network that provides news coverage and political commentary from NBC News on current events. MSNBC is
owned by the NBCUniversal News Group, a unit of the NBCUniversal Television Group division of NBCUniversal (all of which are ultimately owned by Comcast). MSNBC
and its website were founded in 1996 under a partnership between Microsoft and General Electric's NBC unit, hence the network's naming. Although they had the
same name, msnbc.com and MSNBC maintained separate corporate structures and news operations. msnbc.com was headquartered on the Microsoft campus in Redmond,
Washington while MSNBC operated out of NBC's headquarters in New York City. Microsoft divested its stakes in the MSNBC channel in 2005 and in msnbc.com in July
2012. The general news site was rebranded as NBCNews.com, and a new msnbc.com was created as the online home of the cable channel.
</item 1>

<item 2>
Hyper-V
Microsoft Hyper - V, codenamed Viridian and formerly known as Windows Server Virtualization, is a native hypervisor; it can create virtual machines on x86 - 64
systems running Windows. Starting with Windows 8, Hyper - V superseded Windows Virtual PC as the hardware virtualization component of the client editions of
Windows NT. A server computer running Hyper - V can be configured to expose individual virtual machines to one or more networks.
</item 2>

<item 3>
Windows Server 2012
Specification Windows Server 2012 Windows Server 2008 R2 Physical processors 64 64 Logical processors when Hyper - V is disabled 640 256 Logical processors when
Hyper - V is enabled 320 64 Memory 4 TB 2 TB Failover cluster nodes (in any single cluster) 64 16
</item 3>

<item 4>
System X (computing)
System X (pronounced ""System Ten"") was a supercomputer assembled by Virginia Tech's Advanced Research Computing facility in the summer of 2003. Costing US$5.2
million, it was originally composed of 1,100 Apple Power Mac G5 computers with dual 2.0 GHz processors. System X was decommissioned on May 21, 2012.
</item 4>

<item 5>
Daylight saving time
Microsoft Windows keeps the system real-time clock in local time. This causes several problems, including compatibility when multi booting with operating
systems that set the clock to UTC, and double-adjusting the clock when multi booting different Windows versions, such as with a rescue boot disk. This approach
is a problem even in Windows-only systems: there is no support for per-user timezone settings, only a single system-wide setting. In 2008 Microsoft hinted that
future versions of Windows will partially support a Windows registry entry RealTimeIsUniversal that had been introduced many years earlier, when Windows NT
supported RISC machines with UTC clocks, but had not been maintained. Since then at least two fixes related to this feature have been published by Microsoft.
</item 5>

<item 6>
Windows 98
The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating
system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the
operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're
not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
</item 6>

<item 7>
CP/M-86
CP/M-86 was a version of the CP/M operating system that Digital Research (DR) made for the Intel 8086 and Intel 8088. The system commands are the same as in
CP/M-80. Executable files used the relocatable .CMD file format. Digital Research also produced a multi-user multitasking operating system compatible with
CP/M-86, MP/M-86, which later evolved into Concurrent CP/M-86. When an emulator was added to provide PC DOS compatibility, the system was renamed Concurrent
DOS, which later became Multiuser DOS, of which REAL/32 is the latest incarnation. The DOS Plus, FlexOS, and DR DOS families of operating systems started as
derivations of Concurrent DOS as well.
</item 7>

<item 8>
Windows 10 Mobile
Windows 10 Mobile is a mobile operating system developed by Microsoft. First released in 2015, it is a successor to Windows Phone 8.1, but was marketed by
Microsoft as being an edition of its PC operating system Windows 10.
</item 8>

<item 9>
The Rachel Maddow Show
The Rachel Maddow Show (also abbreviated TRMS) is a daily news and opinion television program that airs on MSNBC, running in the 9:00 pm ET timeslot Monday
through Friday. It is hosted by Rachel Maddow, who gained a public profile via her frequent appearances as a progressive pundit on programs aired by MSNBC. It
is based on her former radio show of the same name. The show debuted on September 8, 2008.
</item 9>

<item 10>
Windows 8
The three desktop editions of Windows 8 support 32-bit and 64-bit architectures; retail copies of Windows 8 include install DVDs for both architectures, while
the online installer automatically installs the version corresponding with the architecture of the system's existing Windows installation. The 32-bit version
runs on CPUs compatible with x86 architecture 3rd generation (known as IA-32) or newer, and can run 32-bit and 16-bit applications, although 16-bit support must
be enabled first. (16-bit applications are developed for CPUs compatible with x86 2nd generation, first conceived in 1978. Microsoft started moving away from
this architecture after Windows 95.)
</item 10>

<item 11>
Windows Server 2016
Windows Server 2016 is a server operating system developed by Microsoft as part of the Windows NT family of operating systems, developed concurrently with
Windows 10. The first early preview version (Technical Preview) became available on 1 October 2014 together with the first technical preview of System Center.
Windows Server 2016 was released on 26 September 2016 at Microsoft's Ignite conference and became generally available on 12 October 2016.
</item 11>

<item 12>
History of the web browser
Precursors to the web browser emerged in the form of hyperlinked applications during the mid and late 1980s, and following these, Tim Berners - Lee is credited
with developing in 1990 both the first web server, and the first web browser, called WorldWideWeb (no spaces) and later renamed Nexus. Many others were soon
developed, with Marc Andreessen's 1993 Mosaic (later Netscape), being particularly easy to use and install, and often credited with sparking the internet boom
of the 1990s. Today, the major web browsers are Chrome, Safari, Internet Explorer, Firefox, and Edge.
</item 12>

<item 13>
Xbox One system software
The Xbox One system software, sometimes called the Xbox OS, is the operating system for the eighth-generation home video game console, Xbox One. It is a
Microsoft Windows-based operating system using the Hyper-V virtual machine monitor and contains separate operating systems for games and applications that can
run on the console. It is located on the internal HDD for day-to-day usage, while also being duplicated on the internal NAND storage of the console for recovery
purposes and factory reset functionality.
</item 13>

<item 14>
Windows Server 2012
Unlike its predecessor, Windows Server 2012 has no support for Itanium - based computers, and has four editions. Various features were added or improved over
Windows Server 2008 R2 (with many placing an emphasis on cloud computing), such as an updated version of Hyper - V, an IP address management role, a new version
of Windows Task Manager, and ReFS, a new file system. Windows Server 2012 received generally good reviews in spite of having included the same controversial
Metro - based user interface seen in Windows 8.
</item 14>

<item 15>
Windows Vista
Windows Vista is an operating system that was produced by Microsoft for use on personal computers, including home and business desktops, laptops, tablet PCs and
media center PCs. Development was completed on November 8, 2006, and over the following three months, it was released in stages to computer hardware and
software manufacturers, business customers and retail channels. On January 30, 2007, it was released worldwide and was made available for purchase and download
from the Windows Marketplace; it is the first release of Windows to be made available through a digital distribution platform. The release of Windows Vista came
more than five years after the introduction of its predecessor, Windows XP, the longest time span between successive releases of Microsoft Windows desktop
operating systems.
</item 15>

<item 16>
Windows NT
Windows NT is a family of operating systems produced by Microsoft, the first version of which was released on July 27, 1993. It is a processor-independent,
multiprocessing and multi-user operating system.
</item 16>

<item 17>
MS-DOS
MS - DOS (/ ˌɛmˌɛsˈdɒs / em - ess - DOSS; acronym for Microsoft Disk Operating System) is an operating system for x86 - based personal computers mostly
developed by Microsoft. Collectively, MS - DOS, its rebranding as IBM PC DOS, and some operating systems attempting to be compatible with MS - DOS, are
sometimes referred to as ``DOS ''(which is also the generic acronym for disk operating system). MS - DOS was the main operating system for IBM PC compatible
personal computers during the 1980s and the early 1990s, when it was gradually superseded by operating systems offering a graphical user interface (GUI), in
various generations of the graphical Microsoft Windows operating system.
</item 17>

<item 18>
Windows XP
Windows XP is a personal computer operating system produced by Microsoft as part of the Windows NT family of operating systems. It was released to manufacturing
on August 24, 2001, and broadly released for retail sale on October 25, 2001.
</item 18>

<item 19>
Windows 8
Windows 8 is available in three different editions, of which the lowest version, branded simply as Windows 8, and Windows 8 Pro, were sold at retail in most
countries, and as pre-loaded software on new computers. Each edition of Windows 8 includes all of the capabilities and features of the edition below it, and add
additional features oriented towards their market segments. For example, Pro added BitLocker, Hyper-V, the ability to join a domain, and the ability to install
Windows Media Center as a paid add-on. Users of Windows 8 can purchase a "Pro Pack" license that upgrades their system to Windows 8 Pro through Add features to
Windows. This license also includes Windows Media Center. Windows 8 Enterprise contains additional features aimed towards business environments, and is only
available through volume licensing. A port of Windows 8 for ARM architecture, Windows RT, is marketed as an edition of Windows 8, but was only included as
pre-loaded software on devices specifically developed for it.
</item 19>

<item 20>
Microsoft Windows version history
Microsoft Windows was announced by Bill Gates on November 10, 1983. Microsoft introduced Windows as a graphical user interface for MS - DOS, which had been
introduced a couple of years earlier. In the 1990s, the product line evolved from an operating environment into a fully complete, modern operating system over
two lines of development, each with their own separate codebase.
</item 20>
=== END ITEM id=08544b1b669eab95 ===

=== ITEM id=0d5b608be7cf764d ===
Gold sentences and facts:
Sentence 0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
  Fact 0.0: After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft.
  Fact 0.1: Toronto FC dealt Cancela to the Colorado Rapids in April of the following year in exchange for a Youth International slot.
  Fact 0.2: The Youth International slot was to be held by Toronto until 2009.
  Fact 0.3: The Colorado Rapids waived Cancela before the 2008 season.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids compete as a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids were one of the charter clubs in MLS.

Retrieved items:
<item 1>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 1>

<item 2>
José Cancela
After the 2006 season, Cancela was taken by Toronto FC in the 2006 MLS Expansion Draft, but dealt to the Colorado Rapids in April of the following year in
exchange for a Youth International slot to be held by Toronto until 2009. He was waived by the Rapids before the 2008 season.
</item 2>

<item 3>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 3>

<item 4>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for a total of 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams
are ranked by total points, with the highest - ranked club at the end of the season crowned champion.
</item 4>

<item 5>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 5>

<item 6>
2001–02 WCHL season
The 2001-02 West Coast Hockey League season was the seventh season of the West Coast Hockey League, a North American minor professional league. Eight teams
participated in the regular season, and the Fresno Falcons were the league champions.
</item 6>

<item 7>
David Beckham
By Christmas 2004, with the team sitting in second position in the league, García Remón was dismissed, and Vanderlei Luxemburgo became the new head coach.
However, the well-travelled Brazilian failed to inspire the team to the title as Real again finished the season in second position. On 3 December 2005, Beckham
was sent off for the third time that season in a league match against Getafe CF. A day later Luxemburgo was sacked and was replaced by Juan Ramón López Caro. By
the end of that season, Beckham led La Liga in number of assists.
</item 7>

<item 8>
Christian Sánchez (Mexican footballer)
Christian Emmanuel Sánchez Narváez (born April 4, 1989 in Guadalajara, Jalisco) is a Mexican football defender who plays for Alebrijes de Oaxaca in Ascenso MX.
Sánchez was a member of the 2005 FIFA U-17 World Championship squad that won the championship. Sánchez was transferred to Monarcas Morelia on December 14, 2009
but was released after the season.
</item 8>

<item 9>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 9>

<item 10>
Hugo Casillas
Hugo Casillas (born December 8, 1981 in Guadalajara, Jalisco) is a Mexican soccer player who currently plays defense for Anaheim Bolts of the Professional Arena
Soccer League.
</item 10>

<item 11>
Kalamazoo Kingdom
Kalamazoo Kingdom were an American soccer team, founded in 1996. The team was a member of the United Soccer Leagues Premier Development League (PDL), the fourth
tier of the American Soccer Pyramid, until 2006, when the team left the league and the franchise was terminated.
</item 11>

<item 12>
Southern Football League
For the 1979–80 season, thirteen Premier Division clubs joined the newly formed Alliance Premier League. The Premier Division and Division One were subsequently
merged, and two regional divisions formed.
</item 12>

<item 13>
José Quirante
He played for FC Barcelona and Real Madrid. When playing for Real, he did not give up his attachment to Barcelona. He was the first footballer to play for the
two rivals.
</item 13>

<item 14>
Gerry Morielli
In 1978, Morielli signed with the Houston Hurricane of the North American Soccer League. He would play three seasons with the Hurricane. In the fall of 1978, he
began his indoor career with the Houston Summit of the Major Indoor Soccer League. The Summit drew most of its roster from the Hurricane. After two seasons with
the Summit, Morielli moved to the Baltimore Blast for one season before finishing his career with the Hartford Hellions.
</item 14>

<item 15>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 15>

<item 16>
Jose Miranda (soccer)
In 1989, Miranda joined the Tucson Amigos for the 1989–90 Southwest Independent Soccer League. He earned Rookie of the Year honors with the Amigos. Miranda
graduated from Sunnyside High School. In 1990, Miranda entered Yavapai College where he was a member of the 1990 National Junior College Champions and 1991
National Junior College Runner-Up men’s soccer teams. He then transferred to Sangamon State for the 1992 and 1993 seasons. In 1993, Sangamon State won the NAIA
national men's soccer championship. In 1996, Miranda played for the New Mexico Chiles in the USISL Select League. In 1997, he moved to the Arizona Sahuaros of
the USISL D-3 Pro League. He broke his leg during the season. This led to his taking the boy’s head coaching position at Sunnyside High School. He returned to
playing in 2000 with the Tucson Fireballs. In 2009, Miranda became an assistant coach of the women’s team at Pima Community College.
</item 16>

<item 17>
La Liga
The competition format follows the usual double round - robin format. During the course of a season, which lasts from August to May, each club plays every other
club twice, once at home and once away, for 38 matchdays. Teams receive three points for a win, one point for a draw, and no points for a loss. Teams are ranked
by total points, with the highest - ranked club at the end of the season crowned champion.
</item 17>

<item 18>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 18>

<item 19>
Amanda Cinalli
Amanda Cinalli (born May 10, 1986, in Cleveland, Ohio) is an American soccer forward who played for Atlanta Beat of Women's Professional Soccer, Chicago Red
Stars in Women's Premier Soccer League Elite and was a member of the United States U-23 women's national soccer team. She attended Laurel School in Shaker
Heights, Ohio, and Notre Dame University
</item 19>

<item 20>
Preki
Louis Storm. He played two seasons in St. Louis before being bought by Everton manager Howard Kendall for GBP 100,000 in the summer of 1992 following a trial.
He made 53 appearances for the Blues, 28 of those as a substitute. In June 1994, Preki signed with the San Jose Grizzlies of the Continental Indoor Soccer
League where he rejoined Bob McNab from his Tacoma days. He played eight games, scoring sixteen goals, before returning to England in August 1994 to play for
Portsmouth. On July 5, 1995, the Grizzlies purchased Preki's contract from Portsmouth. He was the CISL's second leading scorer and league MVP.
</item 20>
=== END ITEM id=0d5b608be7cf764d ===
