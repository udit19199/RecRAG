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

=== ITEM id=565deffbcd74184c ===
Gold sentences and facts:
Sentence 0: New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic and was named New Amsterdam in 1626. The city and its surroundings came under English control in 1664. New York served as the capital of the United States from 1785 until 1790. It has been the country's largest city since 1790. The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries and is a globally recognized symbol of the United States and its democracy.
  Fact 0.0: New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic.
  Fact 0.1: New York City was named New Amsterdam in 1626.
  Fact 0.2: The city and its surroundings came under English control in 1664.
  Fact 0.3: New York served as the capital of the United States from 1785 until 1790.
  Fact 0.4: New York City has been the country's largest city since 1790.
  Fact 0.5: The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries.
  Fact 0.6: The Statue of Liberty is a globally recognized symbol of the United States and its democracy.
Sentence 1: After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people. Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
  Fact 1.0: After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees.
  Fact 1.1: The Huguenot refugees received by the Dutch Republic numbered an estimated 75,000 to 100,000 people.
  Fact 1.2: Amongst the Huguenot refugees in the Dutch Republic were 200 clergy.
  Fact 1.3: Many Huguenot refugees came from the region of the Cévennes.
  Fact 1.4: For instance, many Huguenot refugees came from the village of Fraissinet-de-Lozère.
  Fact 1.5: The influx was huge, as the entire population of the Dutch Republic amounted to ca. 2 million at that time.
  Fact 1.6: Around 1700, it is estimated that nearly 25% of the Amsterdam population was Huguenot.
  Fact 1.7: In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants.
  Fact 1.8: In 1715, the Dutch Republic followed Amsterdam and West Frisia in providing full citizens rights to Huguenot immigrants.
  Fact 1.9: Huguenots intermarried with the Dutch from the outset.

Retrieved items:
<item 1>
New Amsterdam
New Amsterdam (Dutch: Nieuw Amsterdam) was a 17th - century Dutch settlement established at the southern tip of Manhattan Island that served as the seat of the
colonial government in New Netherland. The factorij became a settlement outside Fort Amsterdam. The fort was situated on the strategic southern tip of the
island of Manhattan and was meant to defend the fur trade operations of the Dutch West India Company in the North River (Hudson River). In 1624, it became a
provincial extension of the Dutch Republic and was designated as the capital of the province in 1625.
</item 1>

<item 2>
Huguenots
The ties between Huguenots and the Dutch Republic's military and political leadership, the House of Orange-Nassau, which existed since the early days of the
Dutch Revolt, helped support the many early settlements of Huguenots in the Dutch Republic's colonies. They settled at the Cape of Good Hope in South Africa and
New Netherland in North America.
</item 2>

<item 3>
Huguenots
Barred by the government from settling in New France, Huguenots led by Jessé de Forest, sailed to North America in 1624 and settled instead in the Dutch colony
of New Netherland (later incorporated into New York and New Jersey); as well as Great Britain's colonies, including Nova Scotia. A number of New Amsterdam's
families were of Huguenot origin, often having emigrated as refugees to the Netherlands in the previous century. In 1628 the Huguenots established a
congregation as L'Église française à la Nouvelle-Amsterdam (the French church in New Amsterdam). This parish continues today as L'Eglise du Saint-Esprit, part
of the Episcopal (Anglican) communion, and welcomes Francophone New Yorkers from all over the world. Upon their arrival in New Amsterdam, Huguenots were offered
land directly across from Manhattan on Long Island for a permanent settlement and chose the harbor at the end of Newtown Creek, becoming the first Europeans to
live in Brooklyn, then known as Boschwick, in the neighborhood now known as Bushwick.
</item 3>

<item 4>
Huguenots
In the early years, many Huguenots also settled in the area of present-day Charleston, South Carolina. In 1685, Rev. Elie Prioleau from the town of Pons in
France, was among the first to settle there. He became pastor of the first Huguenot church in North America in that city. After the Revocation of the Edict of
Nantes in 1685, several Huguenot families of Norman and Carolingian nobility and descent, including Edmund Bohun of Suffolk England from the Humphrey de Bohun
line of French royalty descended from Charlemagne, Jean Postell of Dieppe France, Alexander Pepin, Antoine Poitevin of Orsement France, and Jacques de Bordeaux
of Grenoble, immigrated to the Charleston Orange district. They were very successful at marriage and property speculation. After petitioning the British Crown
in 1697 for the right to own land in the Baronies, they prospered as slave owners on the Cooper, Ashepoo, Ashley and Santee River plantations they purchased
from the British Landgrave Edmund Bellinger. Some of their descendants moved into the Deep South and Texas, where they developed new plantations.
</item 4>

<item 5>
Huguenots
One of the most prominent Huguenot refugees in the Netherlands was Pierre Bayle. He started teaching in Rotterdam, where he finished writing and publishing his
multi-volume masterpiece, Historical and Critical Dictionary. It became one of the 100 foundational texts of the US Library of Congress. Some Huguenot
descendants in the Netherlands may be noted by French family names, although they typically use Dutch given names. Due to the Huguenots' early ties with the
leadership of the Dutch Revolt and their own participation, some of the Dutch patriciate are of part-Huguenot descent. Some Huguenot families have kept alive
various traditions, such as the celebration and feast of their patron Saint Nicolas, similar to the Dutch Sint Nicolaas (Sinterklaas) feast.
</item 5>

<item 6>
Huguenots
Individual Huguenots settled at the Cape of Good Hope from as early as 1671 with the arrival of François Villion (Viljoen). The first Huguenot to arrive at the
Cape of Good Hope was however Maria de la Queillerie, wife of commander Jan van Riebeeck (and daughter of a Walloon church minister), who arrived on 6 April
1652 to establish a settlement at what is today Cape Town. The couple left for the Far East ten years later. On 31 December 1687 the first organised group of
Huguenots set sail from the Netherlands to the Dutch East India Company post at the Cape of Good Hope. The largest portion of the Huguenots to settle in the
Cape arrived between 1688 and 1689 in seven ships as part of the organised migration, but quite a few arrived as late as 1700; thereafter, the numbers declined
and only small groups arrived at a time.
</item 6>

<item 7>
Huguenots
The first Huguenots to leave France sought freedom from persecution in Switzerland and the Netherlands.[citation needed] A group of Huguenots was part of the
French colonisers who arrived in Brazil in 1555 to found France Antarctique. A couple of ships with around 500 people arrived at the Guanabara Bay, present-day
Rio de Janeiro, and settled in a small island. A fort, named Fort Coligny, was built to protect them from attack from the Portuguese troops and Brazilian Native
Americans. It was an attempt to establish a French colony in South America. The fort was destroyed in 1560 by the Portuguese, who captured part of the
Huguenots. The Portuguese threatened the prisoners with death if they did not convert to Catholicism. The Huguenots of Guanabara, as they are now known,
produced a declaration of faith to express their beliefs to the Portuguese. This was their death sentence. This document, the Guanabara Confession of Faith,
became the first Protestant confession of faith in the whole of the Americas.[citation needed]
</item 7>

<item 8>
Huguenots in South Africa
On 31 December 1687 a group of Huguenots set sail from France as the first of the large scale emigration of Huguenots to the Cape of Good Hope, which took place
during 1688 and 1689. In total some 180 Huguenots from France, and 18 Walloons from the present - day Belgium, eventually settled at the Cape of Good Hope. A
notable example of this is the emigration of Huguenots from La Motte d'Aigues in Provence, France. After this large scale emigration, individual Huguenot
immigrant families arrived at the Cape of Good Hope as late as the first quarter of the 18th century, and the state - subsidised emigration of Huguenots was
stopped in 1706.
</item 8>

<item 9>
New Netherland
On August 27, 1664, four English frigates led by Richard Nicolls sailed into New Amsterdam's harbor and demanded New Netherland's surrender. They met no
resistance because numerous citizens' requests had gone unheeded for protection by a suitable Dutch garrison against ``the deplorable and tragic massacres ''by
the natives. That lack of adequate fortification, ammunition, and manpower made New Amsterdam defenseless, as well as the indifference from the West India
Company to previous pleas for reinforcement of men and ships against`` the continual troubles, threats, encroachments and invasions of the English neighbors.''
Stuyvesant negotiated successfully for good terms from his ``too powerful enemies ''. In the Articles of Transfer, he and his council secured the principle of
religious tolerance in Article VIII, which assured that New Netherlanders`` shall keep and enjoy the liberty of their consciences in religion'' under English
rule. The Articles were largely observed in New Amsterdam and the Hudson River Valley, but they were immediately violated by the English along the Delaware
River, where pillaging, looting, and arson were undertaken under the orders of English officer Sir Robert Carr, Kt.
</item 9>

<item 10>
Huguenots
After the revocation of the Edict of Nantes, the Dutch Republic received the largest group of Huguenot refugees, an estimated total of 75,000 to 100,000 people.
Amongst them were 200 clergy. Many came from the region of the Cévennes, for instance, the village of Fraissinet-de-Lozère. This was a huge influx as the entire
population of the Dutch Republic amounted to ca. 2 million at that time. Around 1700, it is estimated that nearly 25% of the Amsterdam population was
Huguenot.[citation needed] In 1705, Amsterdam and the area of West Frisia were the first areas to provide full citizens rights to Huguenot immigrants, followed
by the Dutch Republic in 1715. Huguenots intermarried with Dutch from the outset.
</item 10>
=== END ITEM id=565deffbcd74184c ===

=== ITEM id=7cea3937d41d5a0c ===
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
Red Army
The Workers' and Peasants' Red Army, frequently shortened to Red Army, was the army and the air force of the Russian Soviet Federative Socialist Republic and,
after 1922, the Union of Soviet Socialist Republics. The army was established immediately after the 1917 October Revolution. The Bolsheviks raised an army to
oppose the military confederations (especially the various groups collectively known as the White Army) of their adversaries during the Russian Civil War.
Beginning in February 1946, the Red Army, along with the Soviet Navy, embodied the main component of the Soviet Armed Forces; taking the official name of
"Soviet Army", until its dissolution in December 1991. The former official name "Red Army" continued to be used as a nickname by both sides throughout the Cold
War.
</item 1>

<item 2>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 2>

<item 3>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 3>

<item 4>
Soviet Union in World War II
Germany invaded Poland on 1 September 1939. Joseph Stalin waited until 17 September before launching his own invasion of Poland. Part of southeastern (Karelia)
and the Salla region of Finland were annexed by the Soviet Union after the Winter War. This was followed by Soviet annexations of Estonia, Latvia, Lithuania,
and parts of Romania (Bessarabia, Northern Bukovina and the Hertza region). It was only in 1989 that the Soviet Union admitted the existence of the secret
protocol of the Nazi - Soviet pact regarding the planned divisions of these territories. The invasion of Bukovina violated the Molotov - Ribbentrop Pact, as it
went beyond the Soviet sphere agreed with the Axis.
</item 4>

<item 5>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 5>

<item 6>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 6>

<item 7>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 7>

<item 8>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 8>

<item 9>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 9>

<item 10>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 10>

<item 11>
Ukraine
Following the Invasion of Poland in September 1939, German and Soviet troops divided the territory of Poland. Thus, Eastern Galicia and Volhynia with their
Ukrainian population became part of Ukraine. For the first time in history, the nation was united.In 1940, the Soviets annexed Bessarabia and northern Bukovina.
The Ukrainian SSR incorporated the northern and southern districts of Bessarabia, northern Bukovina, and the Hertsa region. But it ceded the western part of the
Moldavian Autonomous Soviet Socialist Republic to the newly created Moldavian Soviet Socialist Republic. These territorial gains of the USSR were
internationally recognized by the Paris peace treaties of 1947.
</item 11>

<item 12>
Slavs
Because of the vastness and diversity of the territory occupied by Slavic people, there were several centers of Slavic consolidation. In the 19th century,
Pan-Slavism developed as a movement among intellectuals, scholars, and poets, but it rarely influenced practical politics and did not find support in some
nations that had Slavic origins. Pan-Slavism became compromised when the Russian Empire started to use it as an ideology justifying its territorial conquests in
Central Europe as well as subjugation of other ethnic groups of Slavic origins such as Poles and Ukrainians, and the ideology became associated with Russian
imperialism. The common Slavic experience of communism combined with the repeated usage of the ideology by Soviet propaganda after World War II within the
Eastern bloc (Warsaw Pact) was a forced high-level political and economic hegemony of the USSR dominated by Russians. A notable political union of the 20th
century that covered most South Slavs was Yugoslavia, but it ultimately broke apart in the 1990s along with the Soviet Union.
</item 12>

<item 13>
Battle of Domstadtl
The Battle of Domstadtl, also spelled Domstadt, Czech Domašov, was a battle between Habsburg Monarchy and Kingdom of Prussia at a Moravian village Domašov nad
Bystřicí during the Third Silesian War (part of the Seven Years' War) on 30 June 1758, preceded by a minor clash at Guntramovice (Gundersdorf) on 28 June.
Austrians under the command of Major General Ernst Gideon von Laudon and Major General Joseph von Siskovits attacked and destroyed a supply convoy bound for the
Prussian army besieging Olomouc (Olmütz). The Austrian victory saved the city and the Prussian King Frederick the Great was forced to leave Moravia.
</item 13>

<item 14>
United States Army
Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air
Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers
unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen
under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
</item 14>

<item 15>
United States Army
The United States joined World War II in December 1941 after the Japanese attack on Pearl Harbor. On the European front, U.S. Army troops formed a significant
portion of the forces that captured North Africa and Sicily, and later fought in Italy. On D-Day, June 6, 1944, and in the subsequent liberation of Europe and
defeat of Nazi Germany, millions of U.S. Army troops played a central role. In the Pacific War, U.S. Army soldiers participated alongside the United States
Marine Corps in capturing the Pacific Islands from Japanese control. Following the Axis surrenders in May (Germany) and August (Japan) of 1945, army troops were
deployed to Japan and Germany to occupy the two defeated nations. Two years after World War II, the Army Air Forces separated from the army to become the United
States Air Force in September 1947 after decades of attempting to separate. Also, in 1948, the army was desegregated by order of President Harry S. Truman.
</item 15>

<item 16>
Operation Storm
The HV was supported by the Croatian special police advancing from the Velebit Mountain, and the ARBiH located in the Bihać pocket, in the Army of the Republic
of Serb Krajina's (ARSK) rear. The battle, launched to restore Croatian control of of territory, representing 18.4% of the territory it claimed, and Bosnian
control of Western Bosnia, was the largest European land battle since the Second World War. Operation Storm commenced at dawn on 4 August 1995 and was declared
complete on the evening of 7 August, despite significant mopping-up operations against pockets of resistance lasting until 14 August.
</item 16>

<item 17>
Battle of Osijek
The Battle of Osijek () was the artillery bombardment of the Croatian city of Osijek by the Yugoslav People's Army (JNA) which took place from August 1991 to
June 1992 during the Croatian War of Independence. Shelling peaked in late November and December 1991, then diminished in 1992 after the Vance plan was accepted
by the combatants. Airstrikes and attacks by JNA infantry and armored units against targets in the city accompanied the bombardment, which caused approximately
800 deaths and resulted in a large portion of the city's population leaving. Croatian sources estimated that 6,000 artillery shells were fired against Osijek
over the period.
</item 17>

<item 18>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 18>

<item 19>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 19>

<item 20>
Paul Bader
Paul Bader (20 July 1883 – 28 February 1971) was a "General der Artillerie" (lieutenant general) of the Wehrmacht during World War II who commanded the 2nd
Motorized Infantry Division in the invasions of Poland and France then served as a corps commander and as Military Commander in Serbia. During his time in
occupied Yugoslavia troops under his command engaged in several major anti-Partisan operations, within both the Territory of the Military Commander in Serbia
and in the Independent State of Croatia.
</item 20>
=== END ITEM id=7cea3937d41d5a0c ===

=== ITEM id=e02b315e566e6249 ===
Gold sentences and facts:
Sentence 0: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 0.0: Brazilians of at least partial African heritage make up a large percentage of the population.
  Fact 0.1: Few blacks have been elected as politicians.
  Fact 0.2: The city of Salvador, Bahia is 80% people of color.
  Fact 0.3: Voters have not elected a mayor of color in Salvador, Bahia.
  Fact 0.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 0.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 0.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 0.7: New Orleans elected its first black mayor in the 1970s.
  Fact 0.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 1: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 1.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 1.1: The Sazerac is named for the "Sazerac de Forge et Fils" brand of cognac brandy.
  Fact 1.2: The "Sazerac de Forge et Fils" brand of cognac brandy was the Sazerac's original main ingredient.
  Fact 1.3: The drink is most traditionally a combination of (sentence is cut off in the source; no further facts stated).
Sentence 2: Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
  Fact 2.0: Blanton's is a brand of bourbon whiskey.
  Fact 2.1: Blanton's is produced and marketed by the Sazerac Company.
  Fact 2.2: Blanton's is distilled in Frankfort, Kentucky.
  Fact 2.3: Blanton's is distilled at the Buffalo Trace Distillery.

Retrieved items:
<item 1>
Branch Rickey
Wesley Branch Rickey (December 20, 1881 -- December 9, 1965) was an American sports executive. He was perhaps best known for breaking Major League Baseball's
color barrier by signing African American player Jackie Robinson, for drafting the first Hispanic superstar, Roberto Clemente, for creating the framework for
the modern minor league farm system, for encouraging the Major Leagues to add new teams through his involvement in the proposed Continental League, and for
introducing the batting helmet. He was elected to the Baseball Hall of Fame in 1967.
</item 1>

<item 2>
Blanton's
Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
</item 2>

<item 3>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 3>

<item 4>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 4>

<item 5>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 5>

<item 6>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 6>

<item 7>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 7>

<item 8>
Sam A. LeBlanc III
Samuel Albert LeBlanc, III (born November 12, 1938), is a lawyer from St. Francisville in West Feliciana Parish, Louisiana, who is a Democratic former member of
the Louisiana House of Representatives for District 86 in Jefferson and Orleans parishes. His legislative tenure from 1972 to 1980 corresponded with the first
two terms of Governor Edwin Edwards.
</item 8>

<item 9>
Blumenthal, Texas
Blumenthal is an unincorporated farming and ranching community on the Pedernales River in Gillespie County, in the U.S. state of Texas. It is located halfway
between Fredericksburg and Stonewall on U.S. Highway 290, approximately at the intersection of Jung Lane. The community was believed to have been settled about
1900, and reached its peak population of twenty-five in 1945.
</item 9>

<item 10>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 10>

<item 11>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 11>

<item 12>
Maxwell Land Grant
The Maxwell Land Grant, also known as the Beaubien-Miranda Land Grant, was a Mexican land grant in Colfax County, New Mexico and part of adjoining Las Animas
County, Colorado. This 1841 land grant was one of the largest contiguous private landholdings in the history of the United States. The New Mexico towns of
Cimarron, Colfax, Dawson, Elizabethtown, French, Lynn, Maxwell, Miami, Raton, Rayado, Springer, Ute Park and Vermejo Park, came to be located within the grant,
as well as numerous other towns that are now ghost towns.
</item 12>

<item 13>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 13>

<item 14>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 14>

<item 15>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 15>

<item 16>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 16>

<item 17>
Governor of Texas
The state's first constitution in 1845 established the office of governor, to serve for two years, but no more than four years out of every six (essentially a
limit of no more than two consecutive terms). The 1861 secessionist constitution set the term start date at the first Monday in the November following the
election. The 1866 constitution, adopted just after the American Civil War, increased terms to 4 years, but no more than 8 years out of every 12, and moved the
start date to the first Thursday after the organization of the legislature, or ``as soon thereafter as practicable ''. The Reconstruction constitution of 1869
removed the limit on terms, Texas remains one of 14 states with no gubernatorial term limit. The present constitution of 1876 shortened terms back to two years,
but a 1972 amendment increased it again to four years.
</item 17>

<item 18>
List of mayors of Willoughby
This is a list of the Mayors of Willoughby City Council and its predecessors, a local government area of New South Wales, Australia. The official title of
Mayors while holding office is: His/Her Worship The Mayor of Willoughby. First incorporated on 23 October 1865 as the Municipality of Willoughby, the council
first met to elect six Aldermen and two Auditors on 16 December 1865, in the house of James Harris French and the first Chairman, James William Bligh, was
elected on 1 January 1866. With the enactment of the "Municipalities Act, 1867" the title of Chairman was changed to "Mayor".
</item 18>

<item 19>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 19>

<item 20>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 20>

<item 21>
2017 Atlantic City mayoral election
The 2017 Atlantic City mayoral election was held on November 7, 2017 to elect the Mayor of Atlantic City, New Jersey. Primary elections were held on June 6.
Incumbent Republican Don Guardian lost re-election to a second term to Democratic city councilman Frank Gilliam.
</item 21>

<item 22>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 22>

<item 23>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 23>

<item 24>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 24>

<item 25>
Clement Claiborne Clay
Clement Claiborne Clay (December 13, 1816 – January 3, 1882), also known as C. C. Clay, Jr., was a United States Senator (Democrat) from the state of Alabama
from 1853 to 1861, and a Confederate States Senator from Alabama from 1862 to 1864. His portrait appeared on the Confederate one-dollar note (4th issue and
later).
</item 25>

<item 26>
Edward Burleson
Edward Burleson (December 15, 1798 – December 26, 1851) was the third Vice President of the Republic of Texas. After Texas was annexed to the United States, he
served in the State Senate. Prior to his government service in Texas, he was a commander of Texian Army forces during the Texas Revolution. Before moving to
Texas, he served in militias in Alabama, Missouri, and Tennessee, and fought in the War of 1812. Burleson was the soldier that was given Santa Anna's sword when
he surrendered.
</item 26>

<item 27>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 27>

<item 28>
Birmingham Alabama Temple
In 1998, when the LDS Church announced the intent to build a temple in Alabama two sites were originally considered. The first site revealed that the earth was
too unstable for construction of the necessary size. Obstacles also prevented the project from being built on the second site. Finally in April 1999, the LDS
Church selected a third site and decided that the temple would be built in the suburb of Gardendale where the church already owned property to build a
meetinghouse. The excess land proved an adequate size for one of the LDS Church's new smaller temples. From the groundbreaking to the dedication of the temple
took only eleven months.
</item 28>

<item 29>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 29>

<item 30>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 30>

<item 31>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 31>

<item 32>
James Hannell
James Hannell (1 December 1813 – 31 December 1876) was an auctioneer, publican, and Australian politician elected as a member of the New South Wales Legislative
Assembly, the first Mayor of Newcastle, and the first Mayor of Wickham.
</item 32>

<item 33>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 33>

<item 34>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 34>

<item 35>
History of Austin, Texas
The recorded history of Austin, Texas, began in the 1830s when Anglo - American settlers arrived in Central Texas. In 1837 settlers founded the village of
Waterloo on the banks of the Colorado River, the first permanent settlement in the area. By 1839, Waterloo would adopt the name Austin and become the capital of
the Republic of Texas.
</item 35>

<item 36>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 36>

<item 37>
Freemasonry
Widespread segregation in 19th- and early 20th-century North America made it difficult for African-Americans to join Lodges outside of Prince Hall jurisdictions
– and impossible for inter-jurisdiction recognition between the parallel U.S. Masonic authorities. By the 1980s, such discrimination was a thing of the past,
and today most U.S. Grand Lodges recognise their Prince Hall counterparts, and the authorities of both traditions are working towards full recognition. The
United Grand Lodge of England has no problem with recognising Prince Hall Grand Lodges. While celebrating their heritage as lodges of black Americans, Prince
Hall is open to all men regardless of race or religion.
</item 37>

<item 38>
Al Bell
Al Bell (born Alvertis Isbell, March 15, 1940) is an American record producer, songwriter, and record executive. He is best known as having been an executive
and co-owner of Stax Records, based in Memphis, Tennessee, during the latter half of the label's 19-year existence.
</item 38>

<item 39>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 39>

<item 40>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 40>

<item 41>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 41>

<item 42>
Houston
The racial makeup of the city was 49.3% White, 25.3% African American, 5.3% Asian, 0.7% American Indian, 0.1% Pacific Islander, 16.5% from some other race, and
3.1% from two or more races. In addition, Hispanics made up 37.4% of Houston's population while non-Hispanic whites made up 30.8%, down from 62.4% in 1970.
</item 42>

<item 43>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 43>

<item 44>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 44>

<item 45>
Oscar Branch Colquitt
Oscar Branch Colquitt (December 16, 1861 – March 8, 1940) was the 25th Governor of Texas from January 17, 1911 to January 19, 1915. He was a member of the
Democratic Party. Gov. Colquitt defended the actions of the Texas Rangers who allegedly crossed into Mexico in pursuit of the body of Clemente Vergara in March
1914.
</item 45>

<item 46>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 46>

<item 47>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 47>

<item 48>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 48>

<item 49>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 49>

<item 50>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 50>
=== END ITEM id=e02b315e566e6249 ===
