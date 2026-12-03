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

This file has 6 items.

=== ITEM id=7846d56bdc32b7a1 ===
Gold sentences and facts:
Sentence 0: Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570 kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi).
  Fact 0.0: Cape Verde is also called Cabo Verde
  Fact 0.1: Cabo Verde is officially the Republic of Cabo Verde
  Fact 0.2: Cabo Verde is an island country
  Fact 0.3: Cabo Verde spans an archipelago of 10 volcanic islands
  Fact 0.4: The archipelago of Cabo Verde is in the central Atlantic Ocean
  Fact 0.5: Cabo Verde forms part of the Macaronesia ecoregion
  Fact 0.6: The Macaronesia ecoregion includes the Azores, Canary Islands, Madeira, and the Savage Isles
  Fact 0.7: In ancient times the islands of Cabo Verde were referred to as 'the Islands of the Blessed' or the 'Fortunate Isles'
  Fact 0.8: Cabo Verde is located 570 kilometres (350 mi) west of the Cape Verde Peninsula
  Fact 0.9: The Cape Verde Peninsula is off the coast of Northwest Africa
  Fact 0.10: The islands of Cabo Verde cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi)
Sentence 1: ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
  Fact 1.0: ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2
  Fact 1.1: ISO 3166-2 is part of the ISO 3166 standard
  Fact 1.2: The ISO 3166 standard is published by the International Organization for Standardization (ISO)
  Fact 1.3: ISO 3166-2 defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1

Retrieved items:
<item 1>
ISO 3166-2:AD
ISO 3166-2:AD is the entry for Andorra in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 1>

<item 2>
ISO 3166-2:CH
ISO 3166-2:CH is the entry for Switzerland in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 2>

<item 3>
ISO 3166-2:HU
ISO 3166-2:HU is the entry for Hungary in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 3>

<item 4>
ISO 3166-2:BY
ISO 3166-2:BY is the entry for Belarus in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 4>

<item 5>
ISO 3166-2:IN
ISO 3166-2:IN is the entry for India in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 5>

<item 6>
ISO 3166-2:BE
ISO 3166-2:BE is the entry for Belgium in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 6>

<item 7>
ISO 3166-2:KM
ISO 3166-2:KM is the entry for the Comoros in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 7>

<item 8>
ISO 3166-2:CV
ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 8>

<item 9>
ISO 3166-2:AL
ISO 3166-2:AL is the entry for Albania in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 9>

<item 10>
ISO 3166-2:DM
ISO 3166-2:DM is the entry for Dominica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 10>
=== END ITEM id=7846d56bdc32b7a1 ===

=== ITEM id=c9fbdb004e93d15f ===
Gold sentences and facts:
Sentence 0: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 0.0: Because of its neutrality, Yugoslavia would often be rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 0.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 0.2: One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet.
  Fact 0.3: Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 0.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
Sentence 1: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 1.0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets.
  Fact 1.1: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia.
  Fact 1.2: Tito removed Gošnjak and Hamović due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 2: The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
  Fact 2.0: The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968.
  Fact 2.1: All Warsaw Pact member countries, with the exception of the Socialist Republic of Romania and the People's Republic of Albania, participated in the invasion.
Sentence 3: In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.[citation needed]
  Fact 3.0: In the American Old West, policing was often of very poor quality.
  Fact 3.1: The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.
  Fact 3.2: Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency.
  Fact 3.3: The Pinkerton National Detective Agency was hired by individuals, businessmen, local governments and the federal government.
  Fact 3.4: At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.

Retrieved items:
<item 1>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 1>

<item 2>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 2>

<item 3>
Warsaw Pact
In 1956, following the declaration of the Imre Nagy government of withdrawal of Hungary from the Warsaw Pact, Soviet troops entered the country and removed the
government. Soviet forces crushed the nationwide revolt, leading to the death of an estimated 2,500 Hungarian citizens.
</item 3>

<item 4>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 4>

<item 5>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 5>

<item 6>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 6>

<item 7>
Josip Broz Tito
In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April
1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to
respond to a similar invasion of Yugoslavia.
</item 7>

<item 8>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 8>

<item 9>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 9>

<item 10>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 10>

<item 11>
Police
In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs
and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective
Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those
of the United States Army.[citation needed]
</item 11>

<item 12>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 12>

<item 13>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 13>

<item 14>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 14>

<item 15>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 15>

<item 16>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 16>

<item 17>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 17>

<item 18>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 18>

<item 19>
Pacific War
The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the
Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern
Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang
(consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions
of China).
</item 19>

<item 20>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 20>
=== END ITEM id=c9fbdb004e93d15f ===

=== ITEM id=38fe6d271cef91c9 ===
Gold sentences and facts:
Sentence 0: A Beautiful Mind is the original soundtrack album, on the Decca Records label, of the 2001 film "A Beautiful Mind" starring Russell Crowe, Jennifer Connelly (who won the Academy Award for Best Supporting Actress for her role as "Alicia Nash"), Christopher Plummer and Paul Bettany. The original score and songs were composed and conducted by James Horner.
  Fact 0.0: A Beautiful Mind is the original soundtrack album on the Decca Records label.
  Fact 0.1: A Beautiful Mind is the soundtrack album of the 2001 film 'A Beautiful Mind'.
  Fact 0.2: The 2001 film A Beautiful Mind starred Russell Crowe, Jennifer Connelly, Christopher Plummer, and Paul Bettany.
  Fact 0.3: Jennifer Connelly won the Academy Award for Best Supporting Actress for her role as 'Alicia Nash'.
  Fact 0.4: The original score and songs of A Beautiful Mind were composed by James Horner.
  Fact 0.5: The original score and songs of A Beautiful Mind were conducted by James Horner.
Sentence 1: Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe, specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War (2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
  Fact 1.0: Paul Bettany was born on 27 May 1971.
  Fact 1.1: Paul Bettany is an English actor.
  Fact 1.2: Paul Bettany is known for his voice role as J.A.R.V.I.S. in the Marvel Cinematic Universe.
  Fact 1.3: Paul Bettany is known for his voice role as the Vision in the Marvel Cinematic Universe.
  Fact 1.4: Paul Bettany's Marvel films include Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil War (2016).
  Fact 1.5: Paul Bettany garnered praise for Captain America: Civil War.
  Fact 1.6: Paul Bettany first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000).
  Fact 1.7: Paul Bettany appeared in director Brian Helgeland's film A Knight's Tale (2001).
  Fact 1.8: Paul Bettany has gone on to appear in a wide variety of films.
  Fact 1.9: Paul Bettany appeared in A Beautiful Mind (2001), Master and Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).

Retrieved items:
<item 1>
Ant-Man (film)
Additionally, John Slattery and Hayley Atwell reprise their roles as Howard Stark and Peggy Carter, respectively, from previous MCU media. Slattery stated that
his involvement in Ant - Man was ``not that much more ''than his participation in Iron Man 2, while Atwell described her appearance as being`` more of a
cameo''. Abby Ryder Fortson portrays Cassie, the daughter of Lang and Maggie; Gregg Turkington appears as Dale, the manager of a Baskin - Robbins store; and
Martin Donovan plays Mitchell Carson, a former member of S.H.I.E.L.D. who works for Hydra and looks to purchase the Yellowjacket technology. YouTuber Anna Akana
portrays a writer in Luis' story at the end of the film. Garrett Morris, who portrayed Ant - Man in a Saturday Night Live sketch, appears as a taxi driver. Ant
- Man co-creator Stan Lee makes a cameo appearance in the film as a bartender. Chris Evans and Sebastian Stan make uncredited appearances during the
post-credits scene as Steve Rogers / Captain America and Bucky Barnes / Winter Soldier, respectively.
</item 1>

<item 2>
Samuel L. Jackson
With Jackson's permission, his likeness was used for the Ultimate version of the Marvel Comics character Nick Fury. He has also played Fury in the Marvel
Cinematic Universe (MCU) films Iron Man (2008), Iron Man 2 (2010), Thor (2011), Captain America: The First Avenger (2011), The Avengers (2012), Captain America:
The Winter Soldier (2014), and Avengers: Age of Ultron (2015) as well as the TV show Marvel's Agents of S.H.I.E.L.D..
</item 2>

<item 3>
Black Widow (Natasha Romanova)
Feige indicated interest in doing a solo Black Widow film in September 2010 and in February 2014, development work had begun on it, with Jac Schaeffer hired in
January 2018 to write the script. That July, Cate Shortland was hired to direct. Previously, director Neil Marshall had expressed interest in directing the
film. Black Widow appears in the 2013 direct - to - video anime film Iron Man: Rise of Technovore, voiced by Clare Grant. Black Widow teams up with The Punisher
in the anime film Avengers Confidential: Black Widow & Punisher, voiced by Jennifer Carpenter.
</item 3>

<item 4>
Captain America: Civil War
In 1991, the brainwashed super-soldier James ``Bucky ''Barnes is dispatched from a Hydra base in Siberia to intercept an automobile carrying a case of
super-soldier serum. In the present day, approximately one year after Ultron's defeat in the nation of Sokovia at the hands of the Avengers, Steve Rogers,
Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos. Rumlow blows himself up, hoping to
kill Rogers. When Maximoff throws the explosion into the sky with telekinesis, it damages a nearby building, killing several Wakandan humanitarian workers.
</item 4>

<item 5>
Avengers: Age of Ultron
The Avengers fight amongst themselves when Stark secretly uploads J.A.R.V.I.S. -- who is still operational after hiding from Ultron inside the Internet -- into
the synthetic body. Thor returns to help activate the body, explaining that the gem on its brow -- one of the six Infinity Stones, the most powerful objects in
existence -- was part of his vision. This ``Vision ''and the Maximoffs accompany the Avengers to Sokovia, where Ultron has used the remaining vibranium to build
a machine to lift a large part of the capital city skyward, intending to crash it into the ground to cause global extinction. Banner rescues Romanoff, who
awakens the Hulk for the battle. The Avengers fight Ultron's army while Fury arrives in a Helicarrier with Maria Hill, James Rhodes and S.H.I.E.L.D. agents to
evacuate civilians. Pietro dies when he shields Barton from gunfire, and a vengeful Wanda abandons her post to destroy Ultron's primary body, which allows one
of his drones to activate the machine. The city plummets, but Stark and Thor overload the machine and shatter the landmass.
</item 5>

<item 6>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 6>

<item 7>
Black Widow (Natasha Romanova)
In 2004, Lionsgate Entertainment announced that a Black Widow motion picture, featuring the Natasha Romanova version, was in the script stage by screenwriter -
director David Hayter. Lionsgate subsequently dropped the project. The Ultimate version of Black Widow appears in the Ultimate Avengers animated direct - to -
video movie and its sequel, Ultimate Avengers 2, voiced by Olivia d'Abo. Scarlett Johansson portrays Natasha Romanoff / Black Widow in the Marvel Cinematic
Universe, beginning in 2010. Johansson made her debut appearance in Iron Man 2. She was cast after a scheduling conflict forced Emily Blunt to drop out of the
part. Johansson reprised the role in The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of Ultron (2015), Captain America: Civil War
(2016), Avengers: Infinity War (2018) and will do so again for Infinity War's untitled 2019 sequel.
</item 7>

<item 8>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015) and Captain America: Civil War
(2016), for which he garnered praise. He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and
director Brian Helgeland's film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and
Commander: The Far Side of the World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 8>

<item 9>
Avengers: Age of Ultron
In the aftermath, the Hulk, unwilling to endanger Romanoff by being with her, departs in a Quinjet, while the Vision confronts and seemingly destroys Ultron's
last remaining body.
</item 9>

<item 10>
Avengers: Infinity War
In October 2014, Marvel announced a two - part sequel to Avengers: Age of Ultron, titled Avengers: Infinity War. Part 1 was scheduled to be released on May 4,
2018, with Part 2 scheduled for May 3, 2019. In April 2015, Marvel announced that Anthony and Joe Russo would direct both parts of Avengers: Infinity War, with
back - to - back filming expected to begin in 2016. The same month, Kevin Feige said that the Infinity War films would be two distinct films ``because they
(have) such shared elements, it felt appropriate... to (subtitle the films) like that. But I would n't call it one story that's cut in half. I would say it's
going to be two distinct movies. ''By May 2015, Christopher Markus and Stephen McFeely had signed on to write the screenplays for both parts of the film, which
draws inspiration from Jim Starlin's 1991`` The Infinity Gauntlet'' comic and Jonathan Hickman's 2013 ``Infinity ''comic.
</item 10>

<item 11>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 11>

<item 12>
Paul Bettany
Paul Bettany (born 27 May 1971) is an English actor. He is known for his voice role as J.A.R.V.I.S. and the Vision in the Marvel Cinematic Universe,
specifically the films Iron Man (2008), Iron Man 2 (2010), The Avengers (2012), Iron Man 3 (2013), Avengers: Age of Ultron (2015), and Captain America: Civil
War (2016). He first came to the attention of mainstream audiences when he appeared in the British film Gangster No. 1 (2000), and director Brian Helgeland's
film A Knight's Tale (2001). He has gone on to appear in a wide variety of films, including A Beautiful Mind (2001), Master and Commander: The Far Side of the
World (2003), Dogville (2003), Wimbledon (2004), and the adaptation of the novel The Da Vinci Code (2006).
</item 12>

<item 13>
Hugo Weaving
Hugo Wallace Weaving (born 4 April 1960) is a British - Australian film and stage actor. He is best known for playing Agent Smith in The Matrix trilogy (1999 --
2003), Elrond in The Lord of the Rings (2001 -- 2003) and The Hobbit (2012 -- 2014) film trilogies, V in V for Vendetta (2006), Red Skull in Captain America:
The First Avenger (2011) and Tom Doss in Hacksaw Ridge (2016).
</item 13>

<item 14>
Iron Man 3
Iron Man 3 (stylized onscreen as Iron Man Three) is a 2013 American superhero film based on the Marvel Comics character Iron Man, produced by Marvel Studios and
distributed by Walt Disney Studios Motion Pictures. It is the sequel to 2008's Iron Man and 2010's Iron Man 2, and the seventh film in the Marvel Cinematic
Universe (MCU). The film was directed by Shane Black from a screenplay he co-wrote with Drew Pearce, and stars Robert Downey Jr. as Tony Stark / Iron Man,
alongside Gwyneth Paltrow, Don Cheadle, Guy Pearce, Rebecca Hall, Stephanie Szostak, James Badge Dale, Jon Favreau, and Ben Kingsley. In Iron Man 3, Tony Stark
deals with posttraumatic stress disorder caused by the events of The Avengers, while investigating a string of terrorist attacks led by the mysterious Mandarin,
and comes into a conflict with an old enemy: Aldrich Killian.
</item 14>

<item 15>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015), Captain America: Civil War (2016), Avengers: Infinity War (2018) and the Untitled Avengers film (2019) as a part of the Marvel Cinematic Universe
franchise.
</item 15>

<item 16>
Thanos
The character appears in various Marvel Cinematic Universe films, including The Avengers (2012), portrayed by Damion Poitier, and Guardians of the Galaxy
(2014), Avengers: Age of Ultron (2015), Avengers: Infinity War (2018), and its untitled sequel (2019), portrayed by Josh Brolin through voice and motion
capture. The character has appeared in various comic adaptations, including animated television series, arcade, and video games.
</item 16>

<item 17>
Black Widow (Natasha Romanova)
Scarlett Johansson portrayed the character in the films Iron Man 2 (2010), The Avengers (2012), Captain America: The Winter Soldier (2014), Avengers: Age of
Ultron (2015) and Captain America: Civil War (2016) as a part of the Marvel Cinematic Universe franchise.
</item 17>

<item 18>
List of Marvel Cinematic Universe films
Film U.S. release date Director (s) Screenwriter (s) Producer Iron Man 3 May 3, 2013 (2013 - 05 - 03) Shane Black Drew Pearce and Shane Black Kevin Feige Thor:
The Dark World November 8, 2013 (2013 - 11 - 08) Alan Taylor Christopher Yost and Christopher Markus & Stephen McFeely Captain America: The Winter Soldier April
4, 2014 (2014 - 04 - 04) Anthony and Joe Russo Christopher Markus & Stephen McFeely Guardians of the Galaxy August 1, 2014 (2014 - 08 - 01) James Gunn James
Gunn and Nicole Perlman Avengers: Age of Ultron May 1, 2015 (2015 - 05 - 01) Joss Whedon Ant - Man July 17, 2015 Peyton Reed Edgar Wright & Joe Cornish and Adam
McKay & Paul Rudd
</item 18>

<item 19>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 19>

<item 20>
Andy Serkis
In 2015, Serkis began playing Ulysses Klaue in the Marvel Cinematic Universe, beginning with Avengers: Age of Ultron, which will be followed by Black Panther
(2018). Serkis has his own production company and motion capture workshop, The Imaginarium Studios in London, which he used for Jungle Book. He made his
directorial debut with Imaginarium's 2017 film Breathe.
</item 20>
=== END ITEM id=38fe6d271cef91c9 ===

=== ITEM id=6ab21a93863be906 ===
Gold sentences and facts:
Sentence 0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 0.0: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark.
  Fact 0.1: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 0.2: Fort Hill was the home from 1825 to 1850 of John C. Calhoun.
  Fact 0.3: John C. Calhoun was a leading national politician of the period.
  Fact 0.4: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 1: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 1.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 1.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 1.2: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 1.3: Dean won his home state of Vermont.
  Fact 1.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 1.5: Edwards failed to win a single state other than South Carolina.
  Fact 1.6: Edwards chose to withdraw from the presidential race.
  Fact 1.7: Sharpton followed Edwards in withdrawing from the presidential race a couple weeks later.
  Fact 1.8: Kuninch did not leave the race officially until July.
Sentence 2: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
  Fact 2.0: WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States.
  Fact 2.1: WEKL is licensed by the Federal Communications Commission (FCC) to Augusta, Georgia.
  Fact 2.2: WEKL broadcasts on 102.3 MHz with an ERP of 1.5 kW.
  Fact 2.3: WEKL's studios are located at the Augusta Corporate Center.
  Fact 2.4: The market's other iHeartMedia owned sister stations in Augusta are located at the Augusta Corporate Center.
  Fact 2.5: WEKL's transmitter is located in Augusta near Fort Gordon.
Sentence 3: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 3.0: The comparison table lists Clemson University and University of South Carolina.
  Fact 3.1: Clemson University is located in Clemson; University of South Carolina is located in Columbia.
  Fact 3.2: Clemson University has 23,406 students; University of South Carolina has 34,618 students.
  Fact 3.3: Clemson University's school colors are Clemson Orange and Regalia; University of South Carolina's are Garnet and Black.
  Fact 3.4: Clemson University's nickname is Tigers; University of South Carolina's nickname is Gamecocks.
  Fact 3.5: Clemson University's mascot is The Tiger and The Tiger Cub; University of South Carolina's mascot is Cocky.
  Fact 3.6: Clemson University has 5 national championships; University of South Carolina has 10.

Retrieved items:
<item 1>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 1>

<item 2>
Northwestern University
The football team plays at Ryan Field (formerly known as Dyche Stadium); the basketball, wrestling, and volleyball teams play at Welsh-Ryan Arena.
Northwestern's athletic teams are nicknamed the Wildcats. Before 1924, they were known as "The Purple" and unofficially as "The Fighting Methodists." The name
Wildcats was bestowed upon the university in 1924 by Wallace Abbey, a writer for the Chicago Daily Tribune who wrote that even in a loss to the University of
Chicago, "Football players had not come down from Evanston; wildcats would be a name better suited to [Coach Glenn] Thistletwaite's boys." The name was so
popular that university board members made "wildcats" the official nickname just months later. In 1972, the student body voted to change the official nickname
from "Wildcats" to "Purple Haze" but the new name never stuck.
</item 2>

<item 3>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 3>

<item 4>
Arkansas Razorbacks football
The Arkansas Razorbacks football program represents the University of Arkansas, located in Fayetteville, Arkansas, in the sport of American football. The
Razorbacks compete in the Football Bowl Subdivision (FBS) of the National Collegiate Athletic Association (NCAA) and the Western Division of the Southeastern
Conference (SEC). The program has 1 claimed national championship awarded by the Football Writers Association of America (FWAA) and Helms Athletic Foundation
(HAF) in 1964, 1 unclaimed national championship awarded by the Foundation for the Analysis of Competitions and Tournaments (FACT) in 1977, 13 conference
championships, 45 All - Americans, and an all - time record of 701 -- 475 -- 40. The Razorbacks are the 23rd - ranked team in college football history by total
number of wins. Home games are played at locations on or near the two largest campuses of the University of Arkansas System: Donald W. Reynolds Razorback
Stadium in Fayetteville, and War Memorial Stadium in Little Rock.
</item 4>

<item 5>
1963 NCAA University Division Basketball Tournament
Loyola University Chicago, coached by George Ireland, won the national title with a 60 -- 58 overtime victory in the final game, over the University of
Cincinnati, coached by Ed Jucker. Art Heyman, of Duke University, was named the tournament's Most Outstanding Player. This tournament marked the last time that
a city was host to two straight Final Fours.
</item 5>

<item 6>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 6>

<item 7>
NCAA Division I Women's Basketball Tournament
NCAA Division I Women's Basketball Tournament Current season, competition or edition: 2018 NCAA Division I Women's Basketball Tournament Sport Women's
Basketball Founded 1982 No. of teams 64 Country NCAA Division I (USA) Most recent champion (s) South Carolina (1st) Most titles Connecticut (11) TV partner (s)
ESPN, ESPN2, ESPNU, WatchESPN Official website NCAA.com
</item 7>

<item 8>
John Kerry
In the 2004 Democratic presidential primaries, John Kerry defeated several Democratic rivals, including Sen. John Edwards (D-North Carolina.), former Vermont
Governor Howard Dean and retired Army General Wesley Clark. His victory in the Iowa caucuses is widely believed to be the tipping point where Kerry revived his
sagging campaign in New Hampshire and the February 3, 2004, primary states like Arizona, South Carolina and New Mexico. Kerry then went on to win landslide
victories in Nevada and Wisconsin. Kerry thus won the Democratic nomination to run for President of the United States against incumbent George W. Bush. On July
6, 2004, he announced his selection of John Edwards as his running mate. Democratic strategist Bob Shrum, who was Kerry's 2004 campaign adviser, wrote an
article in Time magazine claiming that after the election, Kerry had said that he wished he'd never picked Edwards, and that the two have since stopped speaking
to each other. In a subsequent appearance on ABC's This Week, Kerry refused to respond to Shrum's allegation, calling it a "ridiculous waste of time."
</item 8>

<item 9>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 9>

<item 10>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 10>
=== END ITEM id=6ab21a93863be906 ===

=== ITEM id=937b6df16d8226fd ===
Gold sentences and facts:
Sentence 0: Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards, suggesting it was intended as a center of commerce.
  Fact 0.0: Alexandria Bucephalous, also known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia, was a city founded by Alexander the Great in memory of his beloved horse Bucephalus.
  Fact 0.1: Alexandria Bucephalous was founded in May 326 BC.
  Fact 0.2: Alexandria Bucephalous was located on the Hydaspes (Jhelum River), east of the Indus River.
  Fact 0.3: Bucephalus had died after the Battle of the Hydaspes in 326 BC.
  Fact 0.4: The garrison of Alexandria Bucephalous was settled with Greek and Iranian veterans and Pauravas locals.
  Fact 0.5: Alexandria Bucephalous had large dockyards, suggesting it was intended as a center of commerce.
Sentence 1: The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time, Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature, theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism. Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
  Fact 1.0: The Hellenistic period covers ancient Greek and Mediterranean history between the death of Alexander the Great in 323 BC and the emergence of the Roman Empire.
  Fact 1.1: The emergence of the Roman Empire is signified by the Battle of Actium in 31 BC.
  Fact 1.2: The Hellenistic period includes the subsequent conquest of Ptolemaic Egypt the following year.
  Fact 1.3: At this time, Greek cultural influence and power was at its peak in Europe, Africa and Asia.
  Fact 1.4: The Hellenistic period saw prosperity and progress in the arts, exploration, literature, theatre, architecture, music, mathematics, philosophy, and science.
  Fact 1.5: Competitive public games took place in the Hellenistic period.
  Fact 1.6: Ideas in biology advanced in the Hellenistic period.
  Fact 1.7: Popular entertainment in theaters existed in the Hellenistic period.
  Fact 1.8: The Hellenistic period is often considered a period of transition, sometimes even of decadence or degeneration, compared to the Greek Classical era.
  Fact 1.9: The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint, and the philosophies of Stoicism and Epicureanism.
  Fact 1.10: Greek science was advanced by the mathematician Euclid and the polymath Archimedes.
  Fact 1.11: The religious sphere expanded to include new gods such as the Greco-Egyptian Serapis.
  Fact 1.12: The religious sphere included eastern deities such as Attis and Cybele.
  Fact 1.13: The Greek adoption of Buddhism is part of the religious expansion of the period.

Retrieved items:
<item 1>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 1>

<item 2>
Gallant Fox
Gallant Fox, a bay horse with a white blaze, was foaled at Claiborne Farm in Paris, Kentucky, and was one of many leading American racehorses sired by the
French-bred stallion Sir Gallahad III. His dam was the mare Marguerite, who also produced Gallant Fox's full brother Fighting Fox, whose wins included the Grand
Union Hotel Stakes, the Wood Memorial Stakes, and the Carter Handicap. Owned by the Belair Stud of Collington, Maryland, Gallant Fox was trained by "Sunny Jim"
Fitzsimmons and ridden in his major victories by Earl Sande.
</item 2>

<item 3>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 3>

<item 4>
Blue Horses
Blue Horses or Die grossen blauen Pferde ("The Large Blue Horses") is a 1911 painting by German painter and printmaker Franz Marc (1880–1916).
</item 4>

<item 5>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 5>

<item 6>
Arthur B. Hancock
Arthur Boyd Hancock (June 26, 1875 - April 1, 1957) was an American breeder of Thoroughbred racehorses who established the renowned Claiborne Farm in Paris,
Kentucky.
</item 6>

<item 7>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 7>

<item 8>
Barnabas
Although the date, place, and circumstances of his death are historically unverifiable, Christian tradition holds that Barnabas was martyred at Salamis, Cyprus,
in 61 AD. He is traditionally identified as the founder of the Cypriot Orthodox Church. The feast day of Barnabas is celebrated on June 11.
</item 8>

<item 9>
William Banting
In the early 19th century, the family business of William Banting of St. James’s Street, London, was among the most eminent companies of funeral directors in
Britain. As funeral directors to the Royal Household itself, the Banting family conducted the funerals of King George III in 1820, King George IV in 1830, the
Duke of Gloucester in 1834, the Duke of Wellington in 1852, Prince Albert in 1861, Prince Leopold in 1884, Queen Victoria in 1901, and King Edward VII in 1910.
The royal undertaking warrant for the Banting family eventually ended in 1928 with the retirement of William Westport Banting.
</item 9>

<item 10>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 10>
=== END ITEM id=937b6df16d8226fd ===

=== ITEM id=3459a613675f0135 ===
Gold sentences and facts:
Sentence 0: The Battle of Palembang was a battle of the Pacific theatre of World War II. It occurred near Palembang, on Sumatra, on 13–15 February 1942. The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War, because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom. With the area's abundant fuel supply and airfield, Palembang offered significant potential as a military base to both the Allies and the Japanese.
  Fact 0.0: The Battle of Palembang was a battle of the Pacific theatre of World War II.
  Fact 0.1: The Battle of Palembang occurred near Palembang, on Sumatra, on 13–15 February 1942.
  Fact 0.2: The Royal Dutch Shell oil refineries at nearby Pladju (or Pladjoe) were the major objectives for the Empire of Japan in the Pacific War.
  Fact 0.3: The refineries were objectives because of an oil embargo imposed on Japan by the United States, the Netherlands, and the United Kingdom.
  Fact 0.4: Palembang had abundant fuel supply and an airfield.
  Fact 0.5: Palembang offered significant potential as a military base to both the Allies and the Japanese.
Sentence 1: Choo Hoey (朱晖, born 20 October 1934, Palembang, Sumatra) is a Singaporean musician and conductor. His father, Choo Seng, migrated from Chaozhou and his mother from Nanjing. He founded the Singapore Symphony Orchestra and was also its first resident conductor and music director.
  Fact 1.0: Choo Hoey (朱晖) was born on 20 October 1934 in Palembang, Sumatra.
  Fact 1.1: Choo Hoey is a Singaporean musician and conductor.
  Fact 1.2: Choo Hoey's father, Choo Seng, migrated from Chaozhou.
  Fact 1.3: Choo Hoey's mother migrated from Nanjing.
  Fact 1.4: Choo Hoey founded the Singapore Symphony Orchestra.
  Fact 1.5: Choo Hoey was the first resident conductor of the Singapore Symphony Orchestra.
  Fact 1.6: Choo Hoey was the first music director of the Singapore Symphony Orchestra.

Retrieved items:
<item 1>
Battle of Szikszó
The Battle of Szikszó was fought in October 1588 between the Kingdom of Hungary and the Ottoman Empire as part of the Long War. The Hungarian forces were fewer
in number, but were victorious over the Ottomans. This unexpected victory was even mentioned by Emperor Rudolf decades after the battle. It was one of the most
glorious Hungarian victories in the post-Mohács period.
</item 1>

<item 2>
Choo Hoey
Choo Hoey (朱晖, born 20 October 1934, Palembang, Sumatra) is a Singaporean musician and conductor. His father, Choo Seng, migrated from Chaozhou and his mother
from Nanjing. He founded the Singapore Symphony Orchestra and was also its first resident conductor and music director.
</item 2>

<item 3>
Battle of Bunker Hill
The battle was a tactical, though somewhat Pyrrhic victory for the British, as it proved to be a sobering experience for them, involving many more casualties
than the Americans had incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular
army troops in battle. Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties
were comparatively much fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 3>

<item 4>
Battle of Porto Praya
The Battle of Porto Praya was a naval battle that took place during the American Revolutionary War on 16 April 1781 between a British squadron under Commodore
George Johnstone and a French squadron under the Bailli de Suffren.
</item 4>

<item 5>
Battle of Leuven (1831)
The Battle of Leuven was a battle of the Ten Days' Campaign during the Belgian Revolution. The battle took place on 12 August and officially ended on 13 August
1831. The Dutch army defeated the Belgian rebels, but were forced to withdraw in order to avoid war with France, as a large French army under Maréchal Gérard
had crossed the border to support the Belgian rebels. They concluded a truce with the Belgians, allowing them to take the city for a few hours on 13 August.
</item 5>

<item 6>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 6>

<item 7>
Battle of Höchst
The Battle of Höchst (20 June 1622) was fought between a combined Catholic League army led by Johan Tzerclaes, Count of Tilly and Gonzalo Fernández de Córdoba
and a Protestant army commanded by Christian the Younger, Duke of Brunswick-Lüneburg, close to the town of Höchst, today a suburb of the city of Frankfurt am
Main. The result was a one-sided Catholic League victory. . The action occurred during the Thirty Years' War.
</item 7>

<item 8>
Battle of the Chesapeake
The Battle of the Chesapeake, also known as the Battle of the Virginia Capes or simply the Battle of the Capes, was a crucial naval battle in the American
Revolutionary War that took place near the mouth of Chesapeake Bay on 5 September 1781. The combatants were a British fleet led by Rear Admiral Sir Thomas
Graves and a French fleet led by Rear Admiral Francois Joseph Paul, the Comte de Grasse. The battle was strategically decisive, in that it prevented the Royal
Navy from reinforcing or evacuating the forces of Lieutenant General Lord Cornwallis at Yorktown, Virginia. The French were able to achieve control of the sea
lanes against the British, allowing them to provide the Franco - American army with siege artillery and French reinforcements -- all of which proved decisive in
the Siege of Yorktown, effectively securing independence for the Thirteen Colonies.
</item 8>

<item 9>
Battle of Bunker Hill
400 3,000 + Casualties and losses 115 killed, 305 wounded, 30 captured (20 POWs died) Total: 450 19 officers killed 62 officers wounded 207 soldiers killed 766
soldiers wounded Total: 1,054
</item 9>

<item 10>
Battle of Contreras
The Battle of Contreras, also known as the Battle of Padierna, took place on 19–20 August 1847, in the final encounters of the Mexican–American War. In the
Battle of Churubusco, fighting continued the following day.
</item 10>

<item 11>
Battle of Suwon Airfield
The Battle of Suwon Airfield was the first aerial battle of the Korean War occurring on June 27, 1950 over Kimpo Airfield and Suwon Airfield. The battle,
between aircraft of the United States and North Korea, ended in a victory for the US Air Force after nine of its aircraft successfully shot down seven North
Korean People's Air Force aircraft. It was the first direct engagement of the Air Battle of South Korea.
</item 11>

<item 12>
Nanjing
Zhu Yousong, however, fared a lot worse than his ancestor Zhu Yuanzhang three centuries earlier. Beset by factional conflicts, his regime could not offer
effective resistance to Qing forces, when the Qing army, led by the Manchu prince Dodo approached Jiangnan the next spring. Days after Yangzhou fell to the
Manchus in late May 1645, the Hongguang Emperor fled Nanjing, and the imperial Ming Palace was looted by local residents. On June 6, Dodo's troops approached
Nanjing, and the commander of the city's garrison, Zhao the Earl of Xincheng, promptly surrendered the city to them. The Manchus soon ordered all male residents
of the city to shave their heads in the Manchu queue way. They requisitioned a large section of the city for the bannermen's cantonment, and destroyed the
former imperial Ming Palace, but otherwise the city was spared the mass murders and destruction that befell Yangzhou.
</item 12>

<item 13>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 13>

<item 14>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 14>

<item 15>
Battle of Bunker Hill
The battle was a tactical victory for the British, but it proved to be a sobering experience for them, involving many more casualties than the Americans had
incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular army troops in battle.
Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties were comparatively much
fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 15>

<item 16>
Battle of Vĩnh Yên
The Battle of Vĩnh Yên (), also called Tran Hung Dao Campaign by Vietminh, which occurred from 13 to 17 January 1951, was a major engagement in the First
Indochina War between the French Union and the Việt Minh. The French Union forces, led by World War II hero Jean de Lattre de Tassigny, inflicted a decisive
defeat on the Việt Minh forces, which were commanded by Võ Nguyên Giáp. The victory marked a turn in the tide of the war, which was previously characterized by
a number of Việt Minh victories.
</item 16>

<item 17>
Leaders of the Vietnam War
He left his country on a French steamer in 1911 and traveled extensively around the world participating actively in the Communist International before returning
to Vietnam in 1941. He then organized and led the Viet Minh to fight for Vietnamese Independence. He became more popular for his declaration of Vietnam
independence from France, which paraphrased a part of the U.S declaration of independence that says ``All men are created equal... ''Since 1945, he became a
prime minister and president of the Democratic Republic of Vietnam (North Vietnam). In the late 1950s, Ho Chi Minh organized another communist guerrilla
movement widely known as Viet Cong in South Vietnam.
</item 17>

<item 18>
Battle of the Slaak
The naval Battle of the Slaak (12 and 13 September 1631) was a Dutch victory during the Eighty Years' War. The Dutch prevented the Spanish army from dividing
the Dutch United Provinces in two.
</item 18>

<item 19>
Joe Ah Chan
Joe Ah Chan ("Chan Hock Joe") (1882–14 December 1959) was a New Zealand greengrocer, horticulturist and wine-maker. He was born in Guangdong Province, China on
1882.
</item 19>

<item 20>
Battle of Baguio (1945)
The Battle of Baguio (Filipino: "Labanan sa Baguio" Ilocano: "Gubat ti Baguio") occurred between 21 February and 26 April 1945, and was part of the greater
Luzon campaign during the Allied liberation of the Philippines at the end of World War II. During the battle, American and Philippine forces recaptured the city
of Baguio on the island of Luzon from a Japanese occupation force. One of the last tank engagements of the Philippine campaign took place during the battle.
Baguio later became the scene of the final surrender of Japanese forces in the Philippines in September 1945.
</item 20>
=== END ITEM id=3459a613675f0135 ===
