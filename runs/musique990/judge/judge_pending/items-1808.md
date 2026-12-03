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

=== ITEM id=e7cc31acfe612136 ===
Gold sentences and facts:
Sentence 0: The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
  Fact 0.0: Marchese Camillo Serafini held the post of Governor of Vatican City from the foundation of the state in 1929 until his death in 1952.
  Fact 0.1: No successor was appointed to the post of Governor of Vatican City.
  Fact 0.2: The post of Governor of Vatican City was not mentioned in the Fundamental Law of Vatican City State.
  Fact 0.3: Pope John Paul II issued the Fundamental Law of Vatican City State on 26 November 2000.
  Fact 0.4: The Fundamental Law of Vatican City State entered into force on 22 February 2001.
Sentence 1: Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published on Holy Thursday, the Pope called it his "Easter gift".
  Fact 1.0: Pacem in terris was a papal encyclical issued by Pope John XXIII on 11 April 1963.
  Fact 1.1: Pacem in terris concerned the rights and obligations of individuals and of the state, as well as the proper relations between states.
  Fact 1.2: Pacem in terris emphasized human dignity and equality among all people.
  Fact 1.3: Pacem in terris made mention of issues such as the rights of women, nuclear non-proliferation, and the United Nations.
  Fact 1.4: Pacem in terris endorsed the issues it mentioned.
  Fact 1.5: Pacem in terris was the last encyclical drafted by John XXIII.
  Fact 1.6: John XXIII had been diagnosed with cancer in September 1962.
  Fact 1.7: John XXIII died two months after the completion of Pacem in terris.
  Fact 1.8: Biographer Peter Hebblethwaite called Pacem in terris Pope John's "last will and testament".
  Fact 1.9: Pacem in terris was published on Holy Thursday.
  Fact 1.10: The Pope called Pacem in terris his "Easter gift".
Sentence 2: Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
  Fact 2.0: Pope John XXIII (25 November 1881 – 3 June 1963) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1958 to 1963.
  Fact 2.1: Pope John Paul II (18 May 1920 – 2 April 2005) reigned as pope of the Roman Catholic Church and sovereign of Vatican City from 1978 to 2005.
  Fact 2.2: The canonizations of Pope John XXIII and Pope John Paul II were held on 27 April 2014.
  Fact 2.3: Pope Francis made the decision to canonize official on 5 July 2013.
  Fact 2.4: The canonization decision followed the recognition of a miracle attributed to the intercession of John Paul II.
  Fact 2.5: John XXIII was canonized for his merits of opening the Second Vatican Council.
  Fact 2.6: The date of the canonization was assigned on 30 September 2013.

Retrieved items:
<item 1>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 1>

<item 2>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 2>

<item 3>
Municipio XIX
The Municipio XIX was an administrative subdivision of the city of Rome. Following the administrative reform of 11 March 2013, it was suppressed and merged into
the new, and coextensive, Municipio XIV. Its territory is situated to the north-west part of the municipality of Rome.
</item 3>

<item 4>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 4>

<item 5>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 5>

<item 6>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 6>

<item 7>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 7>

<item 8>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 8>

<item 9>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 9>

<item 10>
Sacerdotii nostri primordia
Sacerdotii nostri primordia ("From the beginning of our priesthood") was the second encyclical of Pope John XXIII, issued 1 August 1959. It commemorated the
100th anniversary of the death of St. John Vianney, the patron saint of priests.
</item 10>
=== END ITEM id=e7cc31acfe612136 ===

=== ITEM id=09e3933cbc456845 ===
Gold sentences and facts:
Sentence 0: As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships (Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers. Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73 were scuttled by their crews before the end of the war for various causes.
  Fact 0.0: The United Kingdom is an island nation.
  Fact 0.1: The United Kingdom was highly dependent on imported goods.
  Fact 0.2: Britain required more than a million tons of imported material per week in order to be able to survive and fight.
  Fact 0.3: The Battle of the Atlantic was a tonnage war.
  Fact 0.4: In the Battle of the Atlantic, the Allies struggled to supply Britain.
  Fact 0.5: In the Battle of the Atlantic, the Axis attempted to stem the flow of merchant shipping that enabled Britain to keep fighting.
  Fact 0.6: From 1942 onwards, the Axis sought to prevent the build-up of Allied supplies and equipment in the British Isles.
  Fact 0.7: The Axis sought to prevent this build-up in preparation for the invasion of occupied Europe.
  Fact 0.8: The defeat of the U-boat threat was a pre-requisite for pushing back the Axis.
  Fact 0.9: The outcome of the Battle of the Atlantic was a strategic victory for the Allies.
  Fact 0.10: The German blockade failed.
  Fact 0.11: The Allied victory came at great cost.
  Fact 0.12: 3,500 merchant ships were sunk in the Atlantic.
  Fact 0.13: 175 warships were sunk in the Atlantic.
  Fact 0.14: The sinkings cost the loss of 783 U-boats, the majority being Type VII submarines.
  Fact 0.15: 47 German surface warships were lost.
  Fact 0.16: The lost German surface warships included 4 battleships: Scharnhorst, Bismarck, Gneisenau, and Tirpitz.
  Fact 0.17: The lost German surface warships included 9 cruisers.
  Fact 0.18: The lost German surface warships included 7 raiders.
  Fact 0.19: The lost German surface warships included 27 destroyers.
  Fact 0.20: Of the U-boats, 519 were sunk by British, Canadian, or other allied forces.
  Fact 0.21: Of the U-boats, 175 were destroyed by American forces.
  Fact 0.22: Of the U-boats, 15 were destroyed by Soviets.
  Fact 0.23: Of the U-boats, 73 were scuttled by their crews before the end of the war for various causes.
Sentence 1: WEDR (99.1 FM, "99 Jamz") is an urban-formatted radio station serving the South Florida region and licensed to Miami, Florida. WEDR has an unusually wide music selection for a mainstream urban-formatted radio station that ranges from typical hip-hop and R&B to reggaeton. This is because South Florida is a very diversified region that has various music tastes. WEDR's studio is located in Hollywood, Florida. The station is owned by Cox Media Group alongside sister stations WHQT, WFEZ and WFLC.
  Fact 1.0: WEDR (99.1 FM, '99 Jamz') is an urban-formatted radio station.
  Fact 1.1: WEDR serves the South Florida region.
  Fact 1.2: WEDR is licensed to Miami, Florida.
  Fact 1.3: WEDR has an unusually wide music selection for a mainstream urban-formatted radio station.
  Fact 1.4: WEDR's music selection ranges from typical hip-hop and R&B to reggaeton.
  Fact 1.5: South Florida is a very diversified region with various music tastes, which is why WEDR has a wide music selection.
  Fact 1.6: WEDR's studio is located in Hollywood, Florida.
  Fact 1.7: WEDR is owned by Cox Media Group.
  Fact 1.8: WEDR has sister stations WHQT, WFEZ and WFLC.
  Fact 1.9: Cox Media Group owns WHQT, WFEZ and WFLC alongside WEDR.
Sentence 2: Cuban immigrants in the 1960s brought the Cuban sandwich, medianoche, Cuban espresso, and croquetas, all of which have grown in popularity to all Miamians, and have become symbols of the city's varied cuisine. Today, these are part of the local culture, and can be found throughout the city in window cafés, particularly outside of supermarkets and restaurants. Restaurants such as Versailles restaurant in Little Havana is a landmark eatery of Miami. Located on the Atlantic Ocean, and with a long history as a seaport, Miami is also known for its seafood, with many seafood restaurants located along the Miami River, and in and around Biscayne Bay. Miami is also the home of restaurant chains such as Burger King, Tony Roma's and Benihana.
  Fact 2.0: Cuban immigrants in the 1960s brought the Cuban sandwich to Miami.
  Fact 2.1: Cuban immigrants in the 1960s brought medianoche to Miami.
  Fact 2.2: Cuban immigrants in the 1960s brought Cuban espresso to Miami.
  Fact 2.3: Cuban immigrants in the 1960s brought croquetas to Miami.
  Fact 2.4: These foods have grown in popularity to all Miamians.
  Fact 2.5: These foods have become symbols of the city's varied cuisine.
  Fact 2.6: These foods are part of the local culture today.
  Fact 2.7: These foods can be found throughout Miami in window cafés, particularly outside of supermarkets and restaurants.
  Fact 2.8: Versailles restaurant in Little Havana is a landmark eatery of Miami.
  Fact 2.9: Miami is located on the Atlantic Ocean.
  Fact 2.10: Miami has a long history as a seaport.
  Fact 2.11: Miami is known for its seafood.
  Fact 2.12: Many seafood restaurants are located along the Miami River.
  Fact 2.13: Many seafood restaurants are located in and around Biscayne Bay.
  Fact 2.14: Miami is the home of restaurant chains such as Burger King.
  Fact 2.15: Miami is the home of restaurant chains such as Tony Roma's.
  Fact 2.16: Miami is the home of restaurant chains such as Benihana.

Retrieved items:
<item 1>
Franco-Prussian War
To relieve pressure from the expected German attack into Alsace-Lorraine, Napoleon III and the French high command planned a seaborne invasion of northern
Germany as soon as war began. The French expected the invasion to divert German troops and to encourage Denmark to join in the war, with its 50,000-strong army
and the Royal Danish Navy. It was discovered that Prussia had recently built defences around the big North German ports, including coastal artillery batteries
with Krupp heavy artillery, which with a range of 4,000 yards (3,700 m), had double the range of French naval guns. The French Navy lacked the heavy guns to
engage the coastal defences and the topography of the Prussian coast made a seaborne invasion of northern Germany impossible.
</item 1>

<item 2>
Battle of the Atlantic
As an island nation, the United Kingdom was highly dependent on imported goods. Britain required more than a million tons of imported material per week in order
to be able to survive and fight. In essence, the Battle of the Atlantic was a tonnage war: the Allied struggle to supply Britain and the Axis attempt to stem
the flow of merchant shipping that enabled Britain to keep fighting. From 1942 onwards, the Axis also sought to prevent the build - up of Allied supplies and
equipment in the British Isles in preparation for the invasion of occupied Europe. The defeat of the U-boat threat was a pre-requisite for pushing back the
Axis. The outcome of the battle was a strategic victory for the Allies -- the German blockade failed -- but at great cost: 3,500 merchant ships and 175 warships
were sunk in the Atlantic for the loss of 783 U-boats (the majority being Type VII submarines) and 47 German surface warships, including 4 battleships
(Scharnhorst, Bismarck, Gneisenau, and Tirpitz), 9 cruisers, 7 raiders, and 27 destroyers.
</item 2>

<item 3>
Dwight D. Eisenhower
The Germans launched a surprise counter offensive, in the Battle of the Bulge in December 1944, which the Allies turned back in early 1945 after Eisenhower
repositioned his armies and improved weather allowed the Air Force to engage. German defenses continued to deteriorate on both the eastern front with the
Soviets and the western front with the Allies. The British wanted Berlin, but Eisenhower decided it would be a military mistake for him to attack Berlin, and
said orders to that effect would have to be explicit. The British backed down, but then wanted Eisenhower to move into Czechoslovakia for political reasons.
Washington refused to support Churchill's plan to use Eisenhower's army for political maneuvers against Moscow. The actual division of Germany followed the
lines that Roosevelt, Churchill and Stalin had previously agreed upon. The Soviet Red Army captured Berlin in a very large-scale bloody battle, and the Germans
finally surrendered on May 7, 1945.
</item 3>

<item 4>
Battle of the Atlantic
The Battle of the Atlantic was the longest continuous military campaign in World War II, running from 1939 to the defeat of Nazi Germany in 1945, and was a
major part of the Naval history of World War II. At its core was the Allied naval blockade of Germany, announced the day after the declaration of war, and
Germany's subsequent counter-blockade. It was at its height from mid-1940 through to the end of 1943.
</item 4>

<item 5>
Battle of the Atlantic
Of the U-boats, 519 were sunk by British, Canadian, or other allied forces, while 175 were destroyed by American forces; 15 were destroyed by Soviets and 73
were scuttled by their crews before the end of the war for various causes.
</item 5>

<item 6>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 6>

<item 7>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 7>

<item 8>
Strategic bombing during World War II
Strategic bombing during World War II began on 1 September 1939 when Germany invaded Poland and the Luftwaffe (German Air Force) began bombing cities and the
civilian population in Poland in an indiscriminate aerial bombardment campaign. As the war continued to expand, bombing by both the Axis and the Allies
increased significantly. The RAF began bombing Germany in March 1940. In September 1940, the Luftwaffe began targeting British cities in 'The Blitz'. After the
beginning of Operation Barbarossa in June 1941, the Luftwaffe attacked Soviet cities and infrastructure. From 1942 onward, the British bombing campaign against
Germany became less restrictive and increasingly targeted industrial sites and eventually, civilian areas. When the United States began flying bombing missions
against Germany, it reinforced these efforts and controversial firebombings were carried out against Hamburg (1943), Dresden (1945), and other German cities.
</item 8>

<item 9>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 9>

<item 10>
Battle of Frankfurt
The Battle of Frankfurt was a four-day struggle for control of Frankfurt am Main during World War II. The 5th Infantry Division conducted the main attack while
the 6th Armored Division provided support. The city was defended by the LXXX Corps of the Seventh Army.
</item 10>
=== END ITEM id=09e3933cbc456845 ===

=== ITEM id=4e05e585d2ae9bcb ===
Gold sentences and facts:
Sentence 0: Gmina Jordanów is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the town of Jordanów, although the town is not part of the territory of the gmina.
  Fact 0.0: Gmina Jordanów is a rural gmina (administrative district).
  Fact 0.1: Gmina Jordanów is in Sucha County, Lesser Poland Voivodeship.
  Fact 0.2: Gmina Jordanów is in southern Poland.
  Fact 0.3: The seat of Gmina Jordanów is the town of Jordanów.
  Fact 0.4: The town of Jordanów is not part of the territory of Gmina Jordanów.
Sentence 1: The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is 5,738, that of Jordanów is 5,112, and the rural population is 61,469.
  Fact 1.0: The county covers an area.
  Fact 1.1: As of 2006, the total population of the county is 82,045.
  Fact 1.2: As of 2006, the population of Sucha Beskidzka is 9,726.
  Fact 1.3: As of 2006, the population of Maków Podhalański is 5,738.
  Fact 1.4: As of 2006, the population of Jordanów is 5,112.
  Fact 1.5: As of 2006, the rural population of the county is 61,469.

Retrieved items:
<item 1>
Wojciechowice, Opatów County
Wojciechowice is a village in Opatów County, Świętokrzyskie Voivodeship, in south-central Poland. It is the seat of the gmina (administrative district) called
Gmina Wojciechowice. It lies approximately east of Opatów and east of the regional capital Kielce.
</item 1>

<item 2>
Biłgoraj County
Biłgoraj County () is a unit of territorial administration and local government (powiat) in Lublin Voivodeship, eastern Poland. It was established on January 1,
1999, as a result of the Polish local government reforms passed in 1998. Its administrative seat and largest town is Biłgoraj, which lies south of the regional
capital Lublin. The county contains three other towns: Tarnogród, lying south of Biłgoraj, Józefów, lying east of Biłgoraj, and Frampol, north of Biłgoraj.
</item 2>

<item 3>
Gmina Jordanów
Gmina Jordanów is a rural gmina (administrative district) in Sucha County, Lesser Poland Voivodeship, in southern Poland. Its seat is the town of Jordanów,
although the town is not part of the territory of the gmina.
</item 3>

<item 4>
Gmina Tarnów
Gmina Tarnów is a rural gmina (administrative district) in Tarnów County, Lesser Poland Voivodeship, in southern Poland. Its seat is the city of Tarnów,
although the city is not part of the territory of the gmina.
</item 4>

<item 5>
Graph query row:
city_or_town: Gmina Jordanów
kind: rural gmina (administrative district)
relationship: LOCATED_IN
</item 5>

<item 6>
Gmina Łowicz
Gmina Łowicz is a rural gmina (administrative district) in Łowicz County, Łódź Voivodeship, in central Poland. Its seat is the town of Łowicz, although the town
is not part of the territory of the gmina.
</item 6>

<item 7>
Gmina Lubawa
Gmina Lubawa is a rural gmina (administrative district) in Iława County, Warmian-Masurian Voivodeship, in northern Poland. It takes its name from the town of
Lubawa, although the town is not part of the territory of the gmina. The administrative seat of the gmina is the village of Fijewo, which lies close to Lubawa.
</item 7>

<item 8>
Gmina Osina
Gmina Osina is a rural gmina (administrative district) in Goleniów County, West Pomeranian Voivodeship, in north-western Poland. Its seat is the village of
Osina, which lies approximately north-east of Goleniów and north-east of the regional capital Szczecin.
</item 8>

<item 9>
Gmina Włodawa
Gmina Włodawa is a rural gmina (administrative district) in Włodawa County, Lublin Voivodeship, in eastern Poland, on the border with Belarus and Ukraine. Its
seat is the town of Włodawa, although the town is not part of the territory of the gmina.
</item 9>

<item 10>
Sucha County
The county covers an area of . As of 2006 its total population is 82,045, out of which the population of Sucha Beskidzka is 9,726, that of Maków Podhalański is
5,738, that of Jordanów is 5,112, and the rural population is 61,469.
</item 10>
=== END ITEM id=4e05e585d2ae9bcb ===
