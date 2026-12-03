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

This file has 5 items.

=== ITEM id=fdd66eb2028c202e ===
Gold sentences and facts:
Sentence 0: The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003), later Serbia and Montenegro (2003–2006).
  Fact 0.0: The word 'Slavs' was used in the national anthem of the Slovak Republic (1939–1945).
  Fact 0.1: The word 'Slavs' was used in the national anthem of Yugoslavia (1943–1992).
  Fact 0.2: The word 'Slavs' was used in the national anthem of the Federal Republic of Yugoslavia (1992–2003).
  Fact 0.3: The word 'Slavs' was used in the national anthem of Serbia and Montenegro (2003–2006).
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help facing down the Soviets.
  Fact 1.1: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 1.2: Tito removed Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia.
  Fact 1.3: Tito removed Ivan Gošnjak and Rade Hamović due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of the first successful self-loading rifles in service.
  Fact 2.0: The ZH-29 was a semi-automatic rifle.
  Fact 2.1: The ZH-29 was developed in Czechoslovakia during the late 1920s.
  Fact 2.2: The ZH-29 was used by the Chinese National Revolutionary Army.
  Fact 2.3: The ZH-29 is one of the first successful self-loading rifles in service.
Sentence 3: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 3.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 3.1: The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 3.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President.
  Fact 3.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 3.4: As National Guardsmen, soldiers hold status under the authority of the governor of their state or territory.
  Fact 3.5: When activated, National Guard soldiers serve as a reserve of the U.S. Army under the authority of the President.

Retrieved items:
<item 1>
T-28
The Soviets had 411 T-28 tanks when the Germans invaded the Soviet Union in June 1941. A large majority of these were lost during the first two months of the
invasion, many of them abandoned after mechanical breakdown. Some T-28s took part in the 1941 winter defence of Leningrad and Moscow, but after late 1941, they
were rare in Red Army service; a few were operated by enemy forces.
</item 1>

<item 2>
ZH-29
The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of
the first successful self-loading rifles in service.
</item 2>

<item 3>
Slavs
The word "Slavs" was used in the national anthem of the Slovak Republic (1939–1945), Yugoslavia (1943–1992) and the Federal Republic of Yugoslavia (1992–2003),
later Serbia and Montenegro (2003–2006).
</item 3>

<item 4>
Declarations of war during World War II
1941 - 06 - 22 Nazi Germany Italy Romania Soviet Union A timed - declaration of war was given by Germany at the time of the attack Invasion
</item 4>

<item 5>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 5>

<item 6>
United States Army
Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air
Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers
unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen
under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
</item 6>

<item 7>
Battle of Gnila Lipa
The Battle of Gnila Lipa took place early in the World War I on 29–30 August 1914, when the Imperial Russian Army invaded Galicia and engaged the defending
Austro-Hungarian Army. It was part of a larger series of battles known collectively as the Battle of Galicia. The battle ended in a defeat of the
Austro-Hungarian forces.
</item 7>

<item 8>
Red Army
The Workers' and Peasants' Red Army, frequently shortened to Red Army, was the army and the air force of the Russian Soviet Federative Socialist Republic and,
after 1922, the Union of Soviet Socialist Republics. The army was established immediately after the 1917 October Revolution. The Bolsheviks raised an army to
oppose the military confederations (especially the various groups collectively known as the White Army) of their adversaries during the Russian Civil War.
Beginning in February 1946, the Red Army, along with the Soviet Navy, embodied the main component of the Soviet Armed Forces; taking the official name of
"Soviet Army", until its dissolution in December 1991. The former official name "Red Army" continued to be used as a nickname by both sides throughout the Cold
War.
</item 8>

<item 9>
Kh-29
Design started in the late 1970s at the Molniya design bureau in Ukraine on what would be their only air-to-ground munition, but when they moved exclusively to
space work Vympel took over development of the Kh-29. The first firing of the missile took place in 1976 and after extensive trials the Kh-29 was accepted into
service in 1980.
</item 9>

<item 10>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 10>
=== END ITEM id=fdd66eb2028c202e ===

=== ITEM id=00c08e7ead17c8fa ===
Gold sentences and facts:
Sentence 0: The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750 missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
  Fact 0.0: The Ministry of Defence received bids for a new anti-radiation missile in late 1982.
  Fact 0.1: British Aerospace Dynamics offered the ALARM missile.
  Fact 0.2: Texas Instruments teamed with Lucas Aerospace.
  Fact 0.3: Texas Instruments and Lucas Aerospace offered the HARM missile.
  Fact 0.4: Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983.
  Fact 0.5: The initial order was 750 missiles for the RAF.
  Fact 0.6: The selection process was controversial.
  Fact 0.7: The battle between the contractors was bitter.
  Fact 0.8: The Ministry of Defence favoured ALARM to retain UK industrial capabilities.
  Fact 0.9: The Treasury favoured the cheaper and proven HARM missile.
Sentence 1: The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States (US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
  Fact 1.0: The GEC merger created a UK company, compared to what would have been an Anglo-German firm.
  Fact 1.1: The GEC merger made the possibility of further penetration of the United States (US) defence market more likely.
  Fact 1.2: The company was initially called 'New British Aerospace'.
  Fact 1.3: The company was officially formed on 30 November 1999.
  Fact 1.4: The company is known as BAE Systems.

Retrieved items:
<item 1>
A-135 anti-ballistic missile system
The A-135 (NATO: ABM-3 Gorgon) anti-ballistic missile system is a Russian military complex deployed around Moscow to counter enemy missiles targeting the city
or its surrounding areas. It is a successor to the previous A-35, and complies with the 1972 Anti-Ballistic Missile Treaty.
</item 1>

<item 2>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 2>

<item 3>
Sound an Alarm
Sound an Alarm is a 1962 documentary about the role of the Royal Observer Corps during the event of a nuclear attack on the United Kingdom. It was also made in
1971.
</item 3>

<item 4>
ALARM
The Ministry of Defence received bids for a new anti-radiation missile in late 1982; British Aerospace Dynamics offered ALARM while Texas Instruments teamed
with Lucas Aerospace offered its HARM missile. Defence Secretary Michael Heseltine announced the selection of ALARM on 29 July 1983. The initial order was 750
missiles for the RAF. The selection process was controversial; the battle between the contractors was bitter, the Ministry of Defence favoured ALARM to retain
UK industrial capabilities while the Treasury favoured the cheaper and proven HARM.
</item 4>

<item 5>
AGM-86 ALCM
The AGM-86 ALCM is an American subsonic air-launched cruise missile (ALCM) built by Boeing and operated by the United States Air Force. This missile was
developed to increase the effectiveness and survivability of the Boeing B-52H Stratofortress bomber. In combination, the missile dilutes an enemy's forces and
complicates air defense of its territory.
</item 5>

<item 6>
GAM-63 RASCAL
The GAM-63 RASCAL was a supersonic air-to-surface missile that was developed by the Bell Aircraft Company. The RASCAL was the United States Air Force's first
nuclear armed standoff missile. The RASCAL was initially designated the ASM-A-2, then re-designated the B-63 in 1951 and finally re-designated the GAM-63 in
1955. The name RASCAL was the acronym for RAdar SCAnning Link, the missile's guidance system. The RASCAL project was cancelled in September 1958.
</item 6>

<item 7>
ASM-N-5 Gorgon V
The ASM-N-5 Gorgon V was an unpowered air-to-surface missile, developed by the Glenn L. Martin Company during the early 1950s for use by the United States Navy
as a chemical weapon delivery vehicle. Developed from the earlier PTV-N-2 Gorgon IV test vehicle, the program was cancelled without any Gorgon Vs seeing
service.
</item 7>

<item 8>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 8>

<item 9>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 9>

<item 10>
Aerojet
Aerojet was an American rocket and missile propulsion manufacturer based primarily in Rancho Cordova, California, with divisions in Redmond, Washington, Orange
and Gainesville in Virginia, and Camden, Arkansas. Aerojet was owned by GenCorp. In 2013, Aerojet was merged by GenCorp with the former Pratt & Whitney
Rocketdyne to form Aerojet Rocketdyne.
</item 10>
=== END ITEM id=00c08e7ead17c8fa ===

=== ITEM id=ec91d1008614e2bc ===
Gold sentences and facts:
Sentence 0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 0.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 0.1: The Sazerac is named for the 'Sazerac de Forge et Fils' brand of cognac brandy.
  Fact 0.2: The 'Sazerac de Forge et Fils' brand of cognac brandy served as the Sazerac's original main ingredient.
  Fact 0.3: The drink is most traditionally a combination of
Sentence 1: The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
  Fact 1.0: The fleur-de-lis is used by a number of sports teams, especially when it echoes a local flag.
  Fact 1.1: The former Quebec Nordiques National Hockey League team used the fleur-de-lis.
  Fact 1.2: The former Montreal Expos Major League Baseball team used the fleur-de-lis.
  Fact 1.3: The Serie A team Fiorentina uses the fleur-de-lis.
  Fact 1.4: The Bundesliga side SV Darmstadt 98 (also known as Die Lilien -- The Lilies) uses the fleur-de-lis.
  Fact 1.5: The Major League Soccer team the Montreal Impact uses the fleur-de-lis.
  Fact 1.6: The sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League use the fleur-de-lis.
  Fact 1.7: The Rugby League team Wakefield Trinity Wildcats uses the fleur-de-lis.
  Fact 1.8: The NPSL team Detroit City FC uses the fleur-de-lis.
  Fact 1.9: Marc-André Fleury, a Canadian ice hockey goaltender, has a fleur-de-lis logo on his mask.
  Fact 1.10: Georges St-Pierre was the UFC Welterweight Champion from 2006 to 2013.
  Fact 1.11: Georges St-Pierre has a tattoo of the fleur-de-lis on his right calf.
  Fact 1.12: The IT University of Copenhagen's soccer team ITU F.C. has the fleur-de-lis in their logo.
  Fact 1.13: France used the fleur-de-lis symbol in the official emblem on the 2019 FIFA Women's World Cup.
Sentence 2: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
  Fact 2.0: McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey.
  Fact 2.1: McAfee's Benchmark is produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky.
  Fact 2.2: The full name of the McAfee's Benchmark brand on the bottle is 'McAfee's Benchmark Old No. 8 Brand'.
  Fact 2.3: 'Benchmark' is rendered in much larger letters than the rest of the name on the bottle.
  Fact 2.4: The primary McAfee's Benchmark brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon.
  Fact 2.5: The primary McAfee's Benchmark brand expression is aged 'at least 36 months' according to its label.

Retrieved items:
<item 1>
Fleur-de-lis
The fleur - de-lis is used by a number of sports teams, especially when it echoes a local flag. This is true with the former Quebec Nordiques National Hockey
League team and the former Montreal Expos Major League Baseball team, the Serie A team Fiorentina, the Bundesliga side SV Darmstadt 98 (also known as Die Lilien
-- The Lilies), the Major League Soccer team the Montreal Impact, the sports teams of New Orleans, Louisiana in the NFL, NBA and the Pacific Coast League, the
Rugby League team Wakefield Trinity Wildcats and the NPSL team Detroit City FC. Marc - André Fleury, a Canadian ice hockey goaltender, has a fleur - de-lis logo
on his mask. The UFC Welterweight Champion from 2006 to 2013, Georges St - Pierre, has a tattoo of the fleur - de-lis on his right calf. The IT University of
Copenhagen's soccer team ITU F.C. has it in their logo. France used the symbol in the official emblem on the 2019 FIFA Women's World Cup
</item 1>

<item 2>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 2>

<item 3>
Warsaw
The mermaid (syrenka) is Warsaw's symbol and can be found on statues throughout the city and on the city's coat of arms. This imagery has been in use since at
least the mid-14th century. The oldest existing armed seal of Warsaw is from the year 1390, consisting of a round seal bordered with the Latin inscription
Sigilium Civitatis Varsoviensis (Seal of the city of Warsaw). City records as far back as 1609 document the use of a crude form of a sea monster with a female
upper body and holding a sword in its claws. In 1653 the poet Zygmunt Laukowski asks the question:
</item 3>

<item 4>
Dell
Dell service and support brands include the Dell Solution Station (extended domestic support services, previously "Dell on Call"), Dell Support Center (extended
support services abroad), Dell Business Support (a commercial service-contract that provides an industry-certified technician with a lower call-volume than in
normal queues), Dell Everdream Desktop Management ("Software as a Service" remote-desktop management, originally a SaaS company founded by Elon Musk's cousin,
Lyndon Rive, which Dell bought in 2007), and Your Tech Team (a support-queue available to home users who purchased their systems either through Dell's website
or through Dell phone-centers).
</item 4>

<item 5>
University of Miami
University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years
ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost
Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S.
Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis
Website www.miami.edu
</item 5>

<item 6>
Billiken
Today, the Billiken is the official mascot of Saint Louis University and St. Louis University High School, both Jesuit institutions located in St. Louis. The
Billiken is also the official mascot of the Royal Order of Jesters, an invitation only Shriner group, affiliated with Freemasonry. The Billiken also became the
namesake of Billiken Shokai, the Japanese toy & model manufacturing company (established 1976).
</item 6>

<item 7>
McAfee
On January 4, 2006, the Securities and Exchange Commission filed suit against McAfee for overstating its 1998–2000 net revenue by US$622,000,000. Without
admitting any wrongdoing, McAfee simultaneously settled the complaint, and agreed to pay a $50 million penalty and rework its accounting practices. The fine was
for accounting fraud; known as channel stuffing that served to inflate their revenue to their investors.
</item 7>

<item 8>
Mount Macelwane
Mount Macelwane () is the highest peak in the eastern part of the Nash Hills of Antarctica. The peak was positioned by the U.S. Ellsworth–Byrd Traverse Party on
December 14, 1958, and named for Reverend James B. Macelwane, S.J., first chairman of the Technical Panel for Seismology and Gravity of the U.S. National
Committee for the International Geophysical Year, as set up by the National Academy of Sciences. It lies within the Chilean Antarctic Territory.
</item 8>

<item 9>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 9>

<item 10>
Gender symbol
The two standard sex symbols are the Mars symbol ♂ (often considered to represent a shield and spear) for male and Venus symbol ♀ (often considered to represent
a bronze mirror with a handle) for female, derived from astrological symbols, denoting the classical planets Mars and Venus, respectively. They were first used
to denote the effective sex of plants (i.e. sex of individual in a given crossbreed, since most plants are hermaphroditic) by Carl Linnaeus in 1751.
</item 10>

<item 11>
Mosaic
In the small shrine of San Vittore in ciel d'oro, now a chapel of Sant'Ambrogio, every surface is covered with mosaics from the second half of the 5th century.
Saint Victor is depicted in the center of the golden dome, while figures of saints are shown on the walls before a blue background. The low spandrels give space
for the symbols of the four Evangelists.
</item 11>

<item 12>
Red
Surveys show that red is the color most associated with courage. In western countries red is a symbol of martyrs and sacrifice, particularly because of its
association with blood. Beginning in the Middle Ages, the Pope and Cardinals of the Roman Catholic Church wore red to symbolize the blood of Christ and the
Christian martyrs. The banner of the Christian soldiers in the First Crusade was a red cross on a white field, the St. George's Cross. According to Christian
tradition, Saint George was a Roman soldier who was a member of the guards of the Emperor Diocletian, who refused to renounce his Christian faith and was
martyred. The Saint George's Cross became the Flag of England in the 16th century, and now is part of the Union Flag of the United Kingdom, as well as the Flag
of the Republic of Georgia.
</item 12>

<item 13>
Cardinal (Catholic Church)
It is because of the scarlet color of cardinals' vesture that the bird of the same name has become known as such.[citation needed]
</item 13>

<item 14>
Sant'Eustachio
Sant'Eustachio is a Roman Catholic titular church and minor basilica in Rome, named for the martyr Saint Eustace. It is located on Via di Sant'Eustachio in the
rione Sant'Eustachio, a block west of the Pantheon and via della Rotonda, and a block east of Sant'Ivo alla Sapienza and the Via della Dogana Vecchia.
</item 14>

<item 15>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 15>

<item 16>
Mount McCallum
Mount McCallum () is a peak rising to about immediately northwest of the Mount Marwick, in the Explorers Range of the Bowers Mountains in Antarctica. Following
a proposal by M.G. Laird, leader of a New Zealand Antarctic Research Programme geological party to the area, 1981–82, the mountain was named after New Zealand
scientist and mountaineer G. McCallum, who worked in Antarctica in the 1963–64 season, and who perished in an avalanche on Mount Ruapehu, New Zealand, in 1981.
</item 16>

<item 17>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 17>

<item 18>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 18>

<item 19>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 19>

<item 20>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 20>
=== END ITEM id=ec91d1008614e2bc ===

=== ITEM id=60fef615ac576ca2 ===
Gold sentences and facts:
Sentence 0: Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican National Light Welterweight Champion.
  Fact 0.0: Armando 'Chato' Robles was born on January 9, 1978 in Guadalajara, Jalisco, Mexico.
  Fact 0.1: Armando 'Chato' Robles is a Mexican boxer in the Welterweight division.
  Fact 0.2: Armando 'Chato' Robles is the current Mexican National Light Welterweight Champion.
Sentence 1: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 1.0: John Cabot (Italian: Giovanni Caboto) was born around 1450 and died around 1500.
  Fact 1.1: John Cabot was a Venetian navigator and explorer.
  Fact 1.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 1.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 1.4: The Canadian and British governments both marked the 500th anniversary of Cabot's expedition.
  Fact 1.5: The Canadian and British governments both elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site.
  Fact 1.6: Alternative locations for Cabot's first landing site have also been proposed.
Sentence 2: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 2.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 2.1: Paula Santiago is a Mexican mixed media artist.
  Fact 2.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 2.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 2.4: Most of Paula Santiago's work stands out by being made with her own blood and hair.
Sentence 3: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 3.0: Sebastian Cabot is also called Gaboto or Cabot.
  Fact 3.1: Sebastian Cabot lived from 1474 to December 1557.
  Fact 3.2: Sebastian Cabot was an Italian explorer.
  Fact 3.3: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 3.4: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 3.5: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.

Retrieved items:
<item 1>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 1>

<item 2>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 2>

<item 3>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 3>

<item 4>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 4>

<item 5>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 5>

<item 6>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 6>

<item 7>
Zheng He
Zheng He (Chinese: 鄭和; 1371 -- 1433 or 1435) was a Chinese mariner, explorer, diplomat, fleet admiral, and enslaved court eunuch during China's early Ming
dynasty. He was originally born as Ma He in a Muslim family, later adopted the conferred surname Zheng from Emperor Yongle. Zheng commanded expeditionary
voyages to Southeast Asia, South Asia, Western Asia, and East Africa from 1405 to 1433. His larger ships stretched 120 meters or more in length. These carried
hundreds of sailors on four tiers of decks.
</item 7>

<item 8>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 8>

<item 9>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 9>

<item 10>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 10>

<item 11>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 11>

<item 12>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 12>

<item 13>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 13>

<item 14>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 14>

<item 15>
Gaston de Gerlache
Gaston de Gerlache was the son of Adrien de Gerlache and followed in the tracks of his father by leading the second Belgian expedition to Antarctica in
1957–1958, 60 years after his father led the 1897–1899 Belgian Antarctic Expedition with the ship Belgica.
</item 15>

<item 16>
Arto Monaco
Arto Monaco was born November 15, 1913 in Elizabethtown, New York. He died November 21, 2003 in Upper Jay, New York. He was an artist, theme park designer, toy
designer, and cartoonist. Arto is buried in Mountain View Cemetery located in Upper Jay. His mother was Ida Martin. He is the son of Louis B. Monaco, an Italian
immigrant; Italian restaurant owner and entrepreneur. In 1941, he married Glad Burrell of Au Sable Forks, New York.
</item 16>

<item 17>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 17>

<item 18>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 18>

<item 19>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 19>

<item 20>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 20>

<item 21>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 21>

<item 22>
Frederick de Houtman
Frederick de Houtman (1571 – 21 October 1627), or Frederik de Houtman, was a Dutch explorer who sailed along the Western coast of Australia en route to Batavia,
known today as Jakarta in Indonesia. He made observations of the southern stars and possibly contributed to the creation of 12 new southern constellations.
</item 22>

<item 23>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 23>

<item 24>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 24>

<item 25>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 25>

<item 26>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 26>

<item 27>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 27>

<item 28>
Armando Robles
Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican
National Light Welterweight Champion.
</item 28>

<item 29>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 29>

<item 30>
Tabula Rogeriana
The Nuzhat al-mushtāq fi'khtirāq al-āfāq (, lit. "the book of pleasant journeys into faraway lands"), most often known as the Tabula Rogeriana (lit. "The Book
of Roger" in Latin), is a description of the world and world map created by the Arab geographer Muhammad al-Idrisi in 1154. Al-Idrisi worked on the commentaries
and illustrations of the map for fifteen years at the court of the Norman King Roger II of Sicily, who commissioned the work around 1138.
</item 30>

<item 31>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 31>

<item 32>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 32>

<item 33>
History of Australia
The first known landing in Australia by Europeans was by Dutch navigator Willem Janszoon in 1606. Twenty - nine other Dutch navigators explored the western and
southern coasts in the 17th century, and dubbed the continent New Holland. Macassan trepangers visited Australia's northern coasts after 1720, possibly earlier.
Other European explorers followed until, in 1770, Lieutenant James Cook charted the east coast of Australia for Great Britain and returned with accounts
favouring colonisation at Botany Bay (now in Sydney), New South Wales.
</item 33>

<item 34>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 34>

<item 35>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 35>

<item 36>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 36>

<item 37>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 37>

<item 38>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 38>

<item 39>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 39>

<item 40>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 40>

<item 41>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 41>

<item 42>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 42>

<item 43>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 43>

<item 44>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 44>

<item 45>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 45>

<item 46>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 46>

<item 47>
Cornelis de Houtman
Cornelis de Houtman (2 April 1565 – 1 September 1599), brother of Frederick de Houtman, was a Dutch explorer who discovered a new sea route from Europe to
Indonesia and who thus begun the Dutch spice trade. At the time, the Portuguese Empire held a monopoly on the spice trade, and the voyage was a symbolic victory
for the Dutch, even though the voyage itself was a disaster. Houtman was also a spy, having worked against the Portuguese by bringing back to the Netherlands
privileged nautical information obtained during his stay in Portugal.
</item 47>

<item 48>
Portugal
Portugal spearheaded European exploration of the world and the Age of Discovery. Prince Henry the Navigator, son of King João I, became the main sponsor and
patron of this endeavour. During this period, Portugal explored the Atlantic Ocean, discovering several Atlantic archipelagos like the Azores, Madeira, and Cape
Verde, explored the African coast, colonized selected areas of Africa, discovered an eastern route to India via the Cape of Good Hope, discovered Brazil,
explored the Indian Ocean, established trading routes throughout most of southern Asia, and sent the first direct European maritime trade and diplomatic
missions to China and Japan.
</item 48>

<item 49>
Caesar Augustus Rodney
Caesar Augustus Rodney (January 4, 1772 – June 10, 1824) was an American lawyer and politician from Wilmington, in New Castle County, Delaware. He was a member
of the Democratic-Republican Party, who served in the Delaware General Assembly, as well as a U.S. Representative from Delaware, U.S. Senator from Delaware,
U.S. Attorney General, and U.S. Minister to Argentina.
</item 49>

<item 50>
Armando Segato
Armando Segato (; 3 May 1930 – 19 February 1973) was an Italian footballer and manager who played as a midfielder.
</item 50>
=== END ITEM id=60fef615ac576ca2 ===

=== ITEM id=0e5b300b9a90e806 ===
Gold sentences and facts:
Sentence 0: The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they lived. It aired four episodes from November 22 to November 25, 1992.
  Fact 0.0: The Dinosaurs! is an American television miniseries.
  Fact 0.1: The Dinosaurs! was produced by WHYY-TV for PBS in 1992.
  Fact 0.2: The Dinosaurs! featured some of the then-modern theories about dinosaurs and how they lived.
  Fact 0.3: The Dinosaurs! aired four episodes.
  Fact 0.4: The Dinosaurs! episodes aired from November 22 to November 25, 1992.
Sentence 1: Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but sadness & horrors of one kind & another."
  Fact 1.0: Victoria visited mainland Europe regularly for holidays.
  Fact 1.1: In 1889, during a stay in Biarritz, Victoria became the first reigning monarch from Britain to set foot in Spain.
  Fact 1.2: In 1889, Victoria crossed the border into Spain for a brief visit.
  Fact 1.3: By April 1900, the Boer War was so unpopular in mainland Europe that Victoria's annual trip to France seemed inadvisable.
  Fact 1.4: Instead, in 1900 Victoria went to Ireland for the first time since 1861.
  Fact 1.5: Victoria's 1900 trip to Ireland was in part to acknowledge the contribution of Irish regiments to the South African war.
  Fact 1.6: In July 1900, Victoria's second son Alfred ("Affie") died.
  Fact 1.7: Victoria wrote in her journal: "Oh, God! My poor darling Affie gone too".
  Fact 1.8: Victoria wrote in her journal: "It is a horrible year, nothing but sadness & horrors of one kind & another."
Sentence 2: Jenna - Louise Coleman (born 27 April 1986), professionally known as Jenna Coleman, is an English actress and model. Notable for her work in British television, she is best known for her roles as Jasmine Thomas in the soap opera Emmerdale (2005 -- 2009), Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012 -- 2015, 2017) and Queen Victoria in the ITV biographical drama series Victoria (2016 -- present).
  Fact 2.0: Jenna-Louise Coleman was born on 27 April 1986.
  Fact 2.1: Jenna-Louise Coleman, professionally known as Jenna Coleman, is an English actress and model.
  Fact 2.2: Jenna Coleman is notable for her work in British television.
  Fact 2.3: Jenna Coleman is best known for her role as Jasmine Thomas in the soap opera Emmerdale (2005–2009).
  Fact 2.4: Jenna Coleman is best known for her role as Clara Oswald, companion to the Eleventh and Twelfth Doctors in the science fiction series Doctor Who (2012–2015, 2017).
  Fact 2.5: Jenna Coleman is best known for her role as Queen Victoria in the ITV biographical drama series Victoria (2016–present).

Retrieved items:
<item 1>
The Dinosaurs!
The Dinosaurs!, American television miniseries produced by WHYY-TV for PBS in 1992, featuring some of the then-modern theories about dinosaurs and how they
lived. It aired four episodes from November 22 to November 25, 1992.
</item 1>

<item 2>
The White Princess (miniseries)
Jodie Comer as Elizabeth ``Lizzie ''of York, the Queen of England Rebecca Benson as Margaret`` Maggie'' Plantagenet, the Queen's paternal cousin, sister of
Teddy Jacob Collins - Levy as Henry VII, the King of England, Elizabeth's husband Kenneth Cranham as Bishop (later Cardinal) John Morton, a confidant of the
King's mother Essie Davis as Dowager Queen Elizabeth Woodville, the Queen's mother Rossy de Palma as Isabella I of Castile, the Queen of Castile Richard Dillane
as Thomas Stanley, Margaret Beaufort's husband Anthony Flanagan as Francis Lovell, a Yorkist supporter Patrick Gibson as Perkin Warbeck, a pretender to the
English crown and husband of Cathy Gordon Caroline Goodall as Cecily Neville, Duchess of York, the Queen's paternal grandmother. Goodall is the only actor
appearing in both The White Queen and The White Princess.
</item 2>

<item 3>
The White Princess (miniseries)
Goodall is the only actor appearing in both The White Queen and The White Princess. Amy Manson as Catherine ``Cathy ''Gordon, wife of Perkin Warbeck Adrian
Rawlins as John de la Pole, Duke of Suffolk, husband of Eliza de la Pole Vincent Regan as Jasper Tudor, the King's uncle Suki Waterhouse as Cecily of York, the
Queen's sister Joanne Whalley as Margaret, Duchess of Burgundy, the Queen's paternal aunt Andrew Whipp as Sir Richard Pole, husband of Maggie Plantagenet
Michelle Fairley as Margaret Beaufort, the King's mother
</item 3>

<item 4>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Tim Pigott - Smith as Sir Henry Ponsonby Adeel Akhtar as Mohammed
Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury Julian Wadham as Alick Yorke Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as
Miss Phipps Jonathan Harden as The Kaiser Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur Bigge Sukh Ojla as Mrs. Karim
</item 4>

<item 5>
Victoria & Abdul
Judi Dench as Queen Victoria Ali Fazal as Abdul Karim Eddie Izzard as Bertie, Prince of Wales Adeel Akhtar as Mohammed Tim Pigott - Smith as Sir Henry Ponsonby
Olivia Williams as Jane Spencer, Baroness Churchill Fenella Woolgar as Miss Phipps Paul Higgins as Sir James Reid, Physician to the Queen Robin Soans as Arthur
Bigge Julian Wadham as Alick Yorke Simon Callow as Mr. Puccini Michael Gambon as Lord Salisbury
</item 5>

<item 6>
Lady Godiva Rides Again
The film is most notable for the presence of actresses who were later to become famous. Diana Dors, who appears as a beauty queen, was later marketed as the
film's star. It also features Joan Collins in her film debut as an uncredited beauty contestant. Ruth Ellis, the last woman to be executed in England, also
appears as an uncredited beauty queen. Ruth, who was four months pregnant at the time, had dyed her hair black and had styled it into a bob.
</item 6>

<item 7>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 7>

<item 8>
Dinosaur!
Dinosaur! is a 1985 American television documentary film about dinosaurs. It was first broadcast in the United States on November 5, 1985, on CBS. Directed by
Robert Guenette and written by Steven Paul Mark, "Dinosaur!" was hosted by the American actor Christopher Reeve, who some years before had played the leading
role of "Superman".
</item 8>

<item 9>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 9>

<item 10>
When Dinosaurs Roamed America
When Dinosaurs Roamed America (shortened to When Dinosaurs Roamed outside of the U.S.) is a two-hour American television program (produced in the style of a
traditional nature documentary) that first aired on the Discovery Channel on July 15, 2001. The show features the reign of the dinosaurs in America over the
course of more than 160 million years, through five different segments, each with their own variety of flora and fauna. Unlike "Walking with Dinosaurs", the
show's creatures are almost entirely composed of computer-generated imagery, and is also one of the first documentaries to depict dromaeosaurs and
therizinosaurs with nearly full coats of feathers.
</item 10>
=== END ITEM id=0e5b300b9a90e806 ===
