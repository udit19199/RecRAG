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

=== ITEM id=34d448d09e88d208 ===
Gold sentences and facts:
Sentence 0: He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
  Fact 0.0: He made significant career progress through the court of King Vajiravudh.
  Fact 0.1: He left government office to work privately.
  Fact 0.2: The country went through political change that abolished absolute monarchy.
  Fact 0.3: The political change decreased government employment of foreigners.
  Fact 0.4: By adopting a Thai identity and way of life, he remained a relevant and respected figure in Thai architecture.
  Fact 0.5: By marrying a Thai woman and settling down permanently, he remained a relevant and respected figure in Thai architecture.
  Fact 0.6: He later became a lecturer at Chulalongkorn University.
  Fact 0.7: His works include various royal residences and public institutions.
  Fact 0.8: His works ranged in style from Venetian Gothic to modernist.
  Fact 0.9: His works incorporated Thai traditional styles as well.
  Fact 0.10: He contributed to much of Bangkok's architectural heritage.
  Fact 0.11: No complete records of his works were kept.
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 1.1: The neighbours of Bang Bon, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 1.2: The neighbours of Bang Bon include Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province.
  Fact 1.3: The neighbours of Bang Bon include Nong Khaem District of Bangkok.
Sentence 2: The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island Koh Phi Phi.
  Fact 2.0: The Beach is a 2000 English-language drama film.
  Fact 2.1: The Beach was directed by Danny Boyle.
  Fact 2.2: The Beach is based on the 1996 novel of the same name by Alex Garland.
  Fact 2.3: John Hodge adapted the novel for the film The Beach.
  Fact 2.4: The Beach stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle.
  Fact 2.5: The Beach was filmed on the Thai island Koh Phi Phi.

Retrieved items:
<item 1>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 1>

<item 2>
Blue Hawaii
Presley arrived in Hawaii on March 18, 1961, to prepare for a charity concert that he was performing on March 25 to raise funds for the Arizona Memorial at
Pearl Harbor. He arrived at the recording studio on March 21 to start the recording of the film's soundtrack. Three weeks later, location filming had finished,
including scenes at Waikiki Beach, Diamond Head, Mount Tantalus, and Hanauma Bay, a volcanic crater that is open to the sea, near the bedroom community of
Hawaii Kai, a few miles away from Waikiki. Following location filming, the crew returned to the Paramount lot to finish other scenes for the film. Presley would
relax during filming by giving karate demonstrations with his friend and employee, Red West, which resulted in Presley's fingers becoming bruised and swollen.
Wallis warned the female stars of the film to avoid parties hosted by Presley because they were turning up for shooting looking tired.
</item 2>

<item 3>
Planet of the Apes (1968 film)
Filming began on May 21, 1967, and ended on August 10, 1967. Most of the early scenes of a desert - like terrain were shot in northern Arizona near the Grand
Canyon, the Colorado River, Lake Powell, Glen Canyon and other locations near Page, Arizona Most scenes of the ape village, interiors and exteriors, were filmed
on the Fox Ranch in Malibu Creek State Park, northwest of Los Angeles, essentially the backlot of 20th Century Fox. The concluding beach scenes were filmed on a
stretch of California seacoast between Malibu and Oxnard with cliffs that towered 130 feet above the shore. Reaching the beach on foot was virtually impossible,
so cast, crew, film equipment, and even horses had to be lowered in by helicopter. The home movies of Roddy McDowall (on YouTube) show makeup, the Ape Village
set and the beach site / set - a wooden ramp was built around the point from Westward Beach to Pirates Cove for access to the beach set.
</item 3>

<item 4>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 4>

<item 5>
Moonraker (film)
At the Rio de Janeiro location, many months later, Roger Moore arrived several days later than scheduled for shooting due to recurrent health problems and an
attack of kidney stones that he had suffered while in France. After arriving in Rio de Janeiro, Moore was immediately whisked off the plane and went straight to
hair and make - up work, before reboarding the plane, to film the sequence with him arriving as James Bond in the film. Sugarloaf Mountain was a prominent
location in the film, and during filming of the cable car sequence in which Bond and Goodhead are attacked by Jaws during mid-air transportation high above Rio
de Janeiro, the stuntman Richard Graydon slipped and narrowly avoided falling to his death. For the scene in which Jaws bites into the steel tramway cable with
his teeth, the cable was actually made of liquorice, although Richard Kiel was still required to use his steel dentures.
</item 5>

<item 6>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 6>

<item 7>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 7>

<item 8>
The House of Smiles
The House of Smiles () is a 1991 Italian film directed by Marco Ferreri. It depicts a romance between an old man and an old woman inside a care home.
</item 8>

<item 9>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 9>

<item 10>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 10>

<item 11>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 11>

<item 12>
The Almost Perfect Crime
The Almost Perfect Crime, also known as "Delitto quasi perfetto" and "Imperfect Murder", is a 1966 Italian crime-comedy film written and directed by Mario
Camerini.
</item 12>

<item 13>
Malta Story
Malta Story is a 1953 British war film, directed by Brian Desmond Hurst, which is based on the heroic air defence of Malta during the Siege of Malta in the
Second World War. The film uses real and unique footage of the locations at which the battles were fought and includes a love story between a RAF pilot and a
Maltese woman, as well as the anticipated execution of her brother, caught as an Italian spy. The character of "Peter Ross" is loosely based on Adrian
Warburton.
</item 13>

<item 14>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 14>

<item 15>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 15>

<item 16>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 16>

<item 17>
Saving Private Ryan
An elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his knees overcome with
emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion. They suffer heavy
losses in assaulting German defensive positions of artillery and machine guns raining down intense fire on the American forces. Captain John H. Miller of the
2nd Ranger Battalion assembles a group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier lies face
- down in the bloody surf; his pack is stenciled Ryan, S.
</item 17>

<item 18>
Fortore
The river rises from the slopes of Monte Altieri, which reaches above sea level. The Fortore, on the Adriatic side of the Apennines, collects the waters of four
small streams about from San Bartolomeo in Galdo. From there it runs in a northerly direction through a narrow and twisting valley between Daunian Mountains.
After , near Castelvetere in Val Fortore, it exits from the province of Benevento. In its lower course it forms the border between the provinces of Campobasso
and Foggia. The Fortore flows into the Adriatic Sea not far from Lake Lesina.
</item 18>

<item 19>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 19>

<item 20>
Patricia Millardet
Patricia Millardet (born 24 March 1959) is a French actress who played judge Silvia Conti in the Italian mafia series "La Piovra".
</item 20>

<item 21>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 21>

<item 22>
Muscle Beach Party
Muscle Beach Party (1964) is the second of seven beach party films produced by American International Pictures. It stars Frankie Avalon and Annette Funicello
and was directed by William Asher, who also directed four other films in this series.
</item 22>

<item 23>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 23>

<item 24>
Beauty of the World
Beauty of the World () is a 1927 silent Italian film directed by Mario Almirante. The film features an early onscreen performance from Vittorio De Sica.
</item 24>

<item 25>
Planet of the Apes (1968 film)
The remains of the Statue of Liberty were shot in a secluded cove on the far eastern end of Westward Beach, between Zuma Beach and Point Dume in Malibu. As
noted in the documentary Behind the Planet of the Apes, the special effect shot of the half - buried statue was achieved by seamlessly blending a matte painting
with existing cliffs. The shot looking down at Taylor was done from a 70 - foot scaffold, angled over a 1 / 2 - scale papier - mache model of the Statue. The
actors in Planet of the Apes were so affected by their roles and wardrobe that, when not shooting, they automatically segregated themselves with the species
they were portraying.
</item 25>

<item 26>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 26>

<item 27>
L'allenatore nel pallone 2
L'allenatore nel pallone 2 (also known as "Trainer on the Beach 2") is an Italian comedy film of 2008 directed by Sergio Martino. The film is a sequel of
"L'allenatore nel pallone".
</item 27>

<item 28>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 28>

<item 29>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 29>

<item 30>
The Beaches of Agnès
The Beaches of Agnès () is a 2008 French documentary film directed by Agnès Varda. The film is an autobiographical essay where Varda revisits places from her
past, reminisces about life and celebrates her 80th birthday on camera. Varda said it would most likely be her last film, but released the documentary Faces
Places a decade later.
</item 30>

<item 31>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 31>

<item 32>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 32>

<item 33>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 33>

<item 34>
Claudia Cardinale
Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her
mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later
settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native
languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for
Italian films.
</item 34>

<item 35>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 35>

<item 36>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 36>

<item 37>
Saving Private Ryan
In the present day, an elderly veteran visits the Normandy American Cemetery and Memorial with his family. Upon seeing one particular grave, he falls to his
knees overcome with emotion. The scene then shifts to the morning of June 6, 1944, as American soldiers land on Omaha Beach as part of the Normandy Invasion.
They suffer heavy losses in assaulting German positions defended by artillery and machine guns. Captain John H. Miller of the 2nd Ranger Battalion assembles a
group to penetrate the German defenses, leading to a breakout from the beach. Elsewhere on the beach, a dead soldier is face down in the bloody surf; his pack
is stenciled Ryan, S.
</item 37>

<item 38>
Lost (TV series)
Lost was filmed on Panavision 35 mm cameras almost entirely on the Hawaiian island of Oahu given the easily accessible, wide diversity of filming locations. The
original island scenes for the pilot were filmed at Mokulē'ia Beach, near the northwest tip of the island. Later beach scenes take place in secluded spots of
the famous North Shore. Cave scenes in the first season were filmed on a sound stage built at a Xerox parts warehouse, which had been empty since an employee
mass shooting took place there in 1999.  In 2006, the sound-stage and production offices moved to the Hawaii Film Office-operated Hawaii Film Studio, where the
sets depicting Season 2's "Swan Station" and Season 3's "Hydra Station" interiors were built.Various urban areas in and around Honolulu are used as stand-ins
for locations around the world, including California, New York, Iowa, Miami, South Korea, Iraq, Nigeria, United Kingdom, Paris, Thailand, Berlin, Maldives, and
Australia.
</item 38>

<item 39>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 39>

<item 40>
Villa Celiera
Villa Celiera is a "comune" and town in the province of Pescara in the Abruzzo region of Italy. It is located in the Gran Sasso e Monti della Laga National
Park. The economy is based on agriculture (potatoes, cereals) and animal husbandry. The town mayor is Domenico Vespa.
</item 40>

<item 41>
Devil's Highway (film)
Devil's Highway is a 2005 American horror film directed by Fabien Pruvot, written by Jennifer Farrell, and starring Shane Brolly, Robert Miano, Al Sapienza, and
Natassia Malthe as passengers on a bus who are targeted by a demon.
</item 41>

<item 42>
Maria Landi
Maria Landi (15?? – 19 January 1599), was a consort of Monaco by marriage to Ercole Grimaldi, Lord of Monaco.
</item 42>

<item 43>
The Beach (film)
Controversy arose during the making of the film due to 20th Century Fox's bulldozing and landscaping of the natural beach setting of Ko Phi Phi Leh to make it
more ``paradise - like ''. The production altered some sand dunes and cleared some coconut trees and grass to widen the beach. Fox set aside a fund to
reconstruct and return the beach to its natural state; however, lawsuits were filed by environmentalists who believed the damage to the ecosystem was permanent
and restoration attempts had failed. Following shooting of the film, there was a clear flat area at one end of the beach that was created artificially with an
odd layout of trees which was never rectified, and the entire area remained damaged from the original state until the tsunami of 2004.
</item 43>

<item 44>
Woman on the Beach
Woman on the Beach is the seventh feature film by South Korean director Hong Sang-soo, and was released in 2006.
</item 44>

<item 45>
Il figlioccio del padrino
Il figlioccio del padrino ("The Godson of the Godfather") is a 1973 Italian comedy film directed by Mariano Laurenti. A parody of "The Godfather", it was mainly
shot in Acireale. The film got a good commercial success, grossing about 500 million lire.
</item 45>

<item 46>
Marina Giordana
Marina began her acting career with a role in the Italian comedy "Che notte quella notte!" (1976) and the little-known film "Quella strana voglia d'amare"
(1977) but her best-known film is the gritty crime thriller "La belva col mitra" (a.k.a. "The Beast With a Gun") from 1977, starring Helmut Berger and Marisa
Mell.
</item 46>

<item 47>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 47>

<item 48>
Mortu Nega
Mortu Nega (English: "Death Denied" or "Those Whom Death Refused") is a 1988 historic film by Flora Gomes, a director from Guinea-Bissau. "Mortu Nega" was
Gomes' first feature-length film. This is the first docufiction, more precisely the first ethnofiction, from his country that shows, in an expressive and
touching way, the experiences of the Guinea-Bissau War of Independence. This film blends contemporary history with mythology, in this case African mythology.
"Mortu Nega" was the first film produced in independent Guinea-Bissau. Its world premiere was at the Venice Film Festival on August 29, 1988.
</item 48>

<item 49>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 49>

<item 50>
Licata Airfield
Licata Airfield is an abandoned World War II military airfield in Italy, located in the vicinity of Licata, Sicily. It was a temporary fighter airfield
constructed in the immediate aftermath of Operation Husky by Army Engineers using Pierced Steel Planking for its runway, parking and dispersal areas, not
designed for heavy aircraft or for long-term use.
</item 50>
=== END ITEM id=34d448d09e88d208 ===

=== ITEM id=ee7564f3fc78cb27 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel is a sovereign state in Western Asia.
  Fact 0.1: Israel's Hebrew name is Yisrā'el and its Arabic name is Isrāʼīl.
  Fact 0.2: Israel is officially the State of Israel.
  Fact 0.3: The State of Israel's Hebrew name is Medīnat Yisrā'el.
  Fact 0.4: The State of Israel's Arabic name is Dawlat Isrāʼīl.
  Fact 0.5: Israel is situated in the Middle East at the southeastern shore of the Mediterranean Sea.
  Fact 0.6: Israel is situated at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.7: Israel shares land borders with Lebanon to the north.
  Fact 0.8: Israel shares a land border with Syria in the northeast.
  Fact 0.9: Israel shares a land border with Jordan on the east.
  Fact 0.10: The Palestinian territories comprise the West Bank and Gaza Strip, to the east and west of Israel respectively.
  Fact 0.11: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.12: The Palestinian territories are partially controlled by Israel.
  Fact 0.13: Israel shares a land border with Egypt to the southwest.
  Fact 0.14: Israel contains geographically diverse features within its relatively small area.
  Fact 0.15: Israel's financial and technology center is Tel Aviv.
  Fact 0.16: Jerusalem is Israel's self-designated capital.
  Fact 0.17: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 0.18: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 1.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions.
  Fact 1.1: The four former regions of modern-day Saudi Arabia were Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 1.2: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 1.3: Ibn Saud united the four regions into a single state.
  Fact 1.4: Ibn Saud united the four regions through a series of conquests beginning in 1902.
  Fact 1.5: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 1.6: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 1.7: Saudi Arabia has since been an absolute monarchy.
  Fact 1.8: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 1.9: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 1.10: The global spread of Wahhabism is largely financed by the oil and gas trade.
  Fact 1.11: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 1.12: 'The Land of the Two Holy Mosques' refers to Al-Masjid al-Haram in Mecca and Al-Masjid an-Nabawi in Medina.
  Fact 1.13: Mecca and Medina are the two holiest places in Islam.
  Fact 1.14: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 1.15: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 1.16: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 1.17: As of 2017, Saudi Arabia's population is 33 million.
  Fact 1.18: The state's official language is Arabic.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates, Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The exact size of Saudi Arabia remains unknown.
  Fact 2.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government authorization and others undocumented.
  Fact 3.0: Strangers No More is a 2010 short documentary film.
  Fact 3.1: Strangers No More is about a school in Tel Aviv, Israel.
  Fact 3.2: At the school, children from 48 different countries and diverse backgrounds come together to learn.
  Fact 3.3: The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel.
  Fact 3.4: Some of these transnational migrant workers arrived in Israel with government authorization.
  Fact 3.5: Some of these transnational migrant workers in Israel are undocumented.

Retrieved items:
<item 1>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 1>

<item 2>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 2>

<item 3>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 3>

<item 4>
Kharg, Iran
Kharg (; also Romanized as Khārk) is a city in and capital of Kharg District, in Bushehr County, Bushehr Province, Iran. At the 2006 census, its population was
8,196, in 1,963 families. Kharg is located on Kharg Island in the Persian Gulf.
</item 4>

<item 5>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 5>

<item 6>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 6>

<item 7>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 7>

<item 8>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 8>

<item 9>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 9>

<item 10>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 10>

<item 11>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 11>

<item 12>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 12>

<item 13>
Shire of Mirani
The Shire of Mirani was a local government area located in the North Queensland region of Queensland, Australia. The shire, administered from the town of
Mirani, covered an area of , and existed as a local government entity from 1916 until 2008, when it amalgamated with the City of Mackay and the Shire of Sarina
to form the Mackay Region.
</item 13>

<item 14>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 14>

<item 15>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 15>

<item 16>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 16>

<item 17>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 17>

<item 18>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 18>

<item 19>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 19>

<item 20>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 20>
=== END ITEM id=ee7564f3fc78cb27 ===
