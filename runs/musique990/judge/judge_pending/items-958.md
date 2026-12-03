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

=== ITEM id=51187fd3c331d65f ===
Gold sentences and facts:
Sentence 0: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 0.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 0.1: Thailand is a host of the final tournament.
  Fact 0.2: Thailand decided to participate in qualification.
  Fact 0.3: Thailand had automatically qualified for the final tournament.
Sentence 1: Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also remains an issue between Bangladesh and Myanmar.
  Fact 1.0: Myanmar has received extensive military aid from China in the past.
  Fact 1.1: Myanmar has been a member of ASEAN since 1997.
  Fact 1.2: Myanmar gave up its turn to hold the ASEAN chair and host the ASEAN Summit in 2006.
  Fact 1.3: Myanmar chaired the ASEAN forum and hosted the ASEAN Summit in 2014.
  Fact 1.4: In November 2008, Myanmar's political situation with neighbouring Bangladesh became tense.
  Fact 1.5: In November 2008, Myanmar and Bangladesh began searching for natural gas in a disputed block of the Bay of Bengal.
  Fact 1.6: Controversy surrounding the Rohingya population remains an issue between Bangladesh and Myanmar.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 2.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 2.3: Myanmar has the Bay of Bengal to its west.
  Fact 2.4: Myanmar has the Andaman Sea to its south.
  Fact 2.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 3.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 3.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 3.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.

Retrieved items:
<item 1>
1958 Asian Games
A record total of 1,820 athletes representing 20 member nations of the Asian Games Federation participated in the Games. The number of participating countries
was also greatest in comparison to the first two editions of the Games.
</item 1>

<item 2>
Myanmar
The impact of the post-election reforms has been observed in numerous areas, including ASEAN's approval of Myanmar's bid for the position of ASEAN chair in
2014; the visit by United States Secretary of State Hillary Clinton in December 2011 for the encouragement of further progress, which was the first visit by a
Secretary of State in more than fifty years, during which Clinton met with the Burmese president and former military commander Thein Sein, as well as opposition
leader Aung San Suu Kyi; and the participation of Aung San Suu Kyi's National League for Democracy (NLD) party in the 2012 by-elections, facilitated by the
government's abolition of the laws that previously barred the NLD. As of July 2013, about 100 political prisoners remain imprisoned, while conflict between the
Burmese Army and local insurgent groups continues.
</item 2>

<item 3>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 3>

<item 4>
2018 Asia Cup
Originally, the tournament was scheduled to be played in India. It was moved to the United Arab Emirates, following ongoing political tensions between India and
Pakistan.
</item 4>

<item 5>
2014 Thai League Cup
The Thai League Cup is a knock-out football tournament played in Thai sport. Some games are played as a single match, others are played as two-legged contests.
The 2014 Thai League Cup kicked off on 1 February 2014 with the Bangkok & field regional qualifiers. The Thai League Cup has been readmitted back into Thai
football after a 10-year absence. The Thai League Cup is sponsored by Toyota thus naming it Toyota League Cup. The prize money for this prestigious award is
said to be around 5 million baht and the runners-up will be netting 1 million baht.
</item 5>

<item 6>
APEC Vietnam 2006
APEC Vietnam 2006 was a series of political meetings held around Vietnam between the 21 member economies of the Asia-Pacific Economic Cooperation during 2006.
Various meetings were held across Vietnam in 2006. Leaders from all the member countries met from 18 to 19 November 2006 in Hanoi. Notable objectives that APEC
Vietnam 2006 aimed to achieve included advancing free trade and investments, enhancing human security and building stronger societies and a more dynamic and
harmonious community. The theme surrounding this APEC meeting was towards a dynamic community for sustainable development and prosperity.
</item 6>

<item 7>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 7>

<item 8>
2020 AFC U-23 Championship qualification
Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification
despite having automatically qualified for the final tournament.
</item 8>

<item 9>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 9>

<item 10>
Vajiralongkorn Dam
Vajiralongkorn Dam (; ), also called the Khao Laem Dam (), is a concrete-faced rock-fill dam (CFRD) in Thong Pha Phum District in Kanchanaburi, Thailand. The
dam lies across the Khwae Noi River (River Kwai) and was renamed Vajiralongkorn Dam after King Vajiralongkorn on 13 July 2001 when he was crown prince.
Vajiralongkorn Dam is Thailand's first CFRD and supplies a 300 MW hydroelectric power station with water. The dam was built and is managed by the Electricity
Generating Authority of Thailand (EGAT).
</item 10>

<item 11>
Lam Takhong Dam
The Lam Takhong Dam (; ) is an embankment dam on the Lam Takhong River between Pak Chong District and Sikhio District in Nakhon Ratchasima Province, Thailand.
The dam was originally constructed in 1974 for the purposes of irrigation and water supply but after 2002, its water storage also serves as the lower reservoir
for the Lam Takhong pumped storage power plant, Thailand's first power plant of that type.
</item 11>

<item 12>
Myanmar
Myanmar has received extensive military aid from China in the past Myanmar has been a member of ASEAN since 1997. Though it gave up its turn to hold the ASEAN
chair and host the ASEAN Summit in 2006, it chaired the forum and hosted the summit in 2014. In November 2008, Myanmar's political situation with neighbouring
Bangladesh became tense as they began searching for natural gas in a disputed block of the Bay of Bengal. Controversy surrounding the Rohingya population also
remains an issue between Bangladesh and Myanmar.
</item 12>

<item 13>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 13>

<item 14>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 14>

<item 15>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam (until 1939 and again from 1946 to 1948), is a country at the
centre of the Indochinese peninsula in Southeast Asia. It is bordered to the north by Myanmar and Laos, to the east by Laos and Cambodia, to the south by the
Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its maritime boundaries include Vietnam in the Gulf of
Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. The capital and largest city is Bangkok. With around 69 million people,
Thailand is the 20th-most - populous country in the world.
</item 15>

<item 16>
That Dam
That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to
protect them from an invasion by the Siamese army in 1827.
</item 16>

<item 17>
2009 FIFA Beach Soccer World Cup
The 2009 FIFA Beach Soccer World Cup was the fifth edition of the FIFA Beach Soccer World Cup, governed by FIFA. Previous editions before 2005 were not governed
by FIFA and were held under the title "Beach Soccer World Championships". Overall, this was the fifteenth edition of the World Cup since its establishment in
1995. It took place in Dubai, the United Arab Emirates, the second tournament to take place outside Brazil and the last tournament to take place on an annual
basis, between 16 November and 22 November 2009. The winners of the tournament were Brazil, who won their fourth consecutive FIFA Beach Soccer World Cup title
and their thirteenth title overall.
</item 17>

<item 18>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 18>

<item 19>
2018 NCAA Division I Men's Basketball Tournament
For the fourth time, the Alamodome and city of San Antonio are hosting the Final Four. This is the first tournament since 1994 in which no games were played in
an NFL stadium, as the Alamodome is a college football stadium, although the Alamodome hosted some home games for the New Orleans Saints during their 2005
season. The 2018 tournament featured three new arenas in previous host cities. Philips Arena, the home of the Atlanta Hawks and replacement for the previously
used Omni Coliseum, hosted the South regional games, and the new Little Caesars Arena, home of the Detroit Pistons and Detroit Red Wings, hosted games. And for
the first time since 1994, the tournament returned to Wichita and the state of Kansas where Intrust Bank Arena hosted first round games.
</item 19>

<item 20>
Sarawak Stadium
It was built in 1995 for the 1997 FIFA World Youth Championship. The stadium is adjacent to the old stadium, the Sarawak State Stadium (Stadium Negeri) that was
previously used to stage various tournaments and championship.
</item 20>
=== END ITEM id=51187fd3c331d65f ===

=== ITEM id=e00ea7f637743c0a ===
Gold sentences and facts:
Sentence 0: Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs "Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
  Fact 0.0: Study in Brown is an album by Clifford Brown and Max Roach.
  Fact 0.1: Study in Brown was released on EmArcy Records in 1955.
  Fact 0.2: Study in Brown consists predominantly of originals.
  Fact 0.3: The originals on Study in Brown are by members of the band.
  Fact 0.4: 'Lands End' is by tenor saxophonist Harold Land.
  Fact 0.5: 'Sandu' is by Brown.
  Fact 0.6: 'Lands End' and 'Sandu' have become jazz standards.
  Fact 0.7: 'George's Dilemma' is also known as 'Ulcer Department'.
  Fact 0.8: Brown's solo on 'Cherokee' is among the most acclaimed solos in jazz.
Sentence 1: EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic spelling of "MRC", the initials for Mercury Record Company.
  Fact 1.0: EmArcy Records is a jazz record label.
  Fact 1.1: EmArcy Records was founded in 1954 by Mercury Records.
  Fact 1.2: EmArcy Records is today a European jazz label.
  Fact 1.3: EmArcy Records is owned by Universal Music Group.
  Fact 1.4: The name EmArcy is a phonetic spelling of 'MRC'.
  Fact 1.5: 'MRC' stands for the initials of Mercury Record Company.
Sentence 2: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 2.0: Santa Monica was long inhabited by the Tongva people.
  Fact 2.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 2.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 2.3: The party of Gaspar de Portolà camped near the present day intersection of Barrington and Ohio Avenues.
  Fact 2.4: The party of Gaspar de Portolà camped there on August 3, 1769.
  Fact 2.5: There are two different versions of the naming of the city.
  Fact 2.6: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 2.7: Saint Monica's feast day is actually May 4.
  Fact 2.8: Another version says Juan Crespí named the city on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 2.9: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

Retrieved items:
<item 1>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 1>

<item 2>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 2>

<item 3>
Ian Brownlie
Sir Ian Brownlie (19 September 1932, Liverpool – 3 January 2010, Cairo) was a British practising barrister, specialising in international law. After an
education at Hertford College, Oxford, he was called to the Bar by Gray's Inn in 1958 and was a tenant at Blackstone Chambers from 1983 until his death on 3
January 2010. He was a member of the Communist Party until the Soviet Union's invasion of Czechoslovakia in 1968.
</item 3>

<item 4>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 4>

<item 5>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 5>

<item 6>
Brown and Roach Incorporated
Brown and Roach Incorporated is an album by American jazz trumpeter Clifford Brown and drummer Max Roach featuring tracks recorded in August 1954 and released
on the EmArcy label.
</item 6>

<item 7>
Jam Session (album)
Jam Session is a live album by American trumpeters Clifford Brown, Clark Terry and Canadian trumpeter Maynard Ferguson featuring tracks recorded in early 1954
and released on the EmArcy label. The album was recorded at the same session that produced Dinah Washington's "Dinah Jams" and is often credited to the Clifford
Brown All Stars.
</item 7>

<item 8>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 8>

<item 9>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 9>

<item 10>
Dwight D. Eisenhower
In November 1942, he was also appointed Supreme Commander Allied Expeditionary Force of the North African Theater of Operations (NATOUSA) through the new
operational Headquarters Allied (Expeditionary) Force Headquarters (A(E)FHQ). The word "expeditionary" was dropped soon after his appointment for security
reasons. The campaign in North Africa was designated Operation Torch and was planned underground within the Rock of Gibraltar. Eisenhower was the first
non-British person to command Gibraltar in 200 years.
</item 10>
=== END ITEM id=e00ea7f637743c0a ===

=== ITEM id=e194130974be724c ===
Gold sentences and facts:
Sentence 0: Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie Richmond which was recorded in 1957 and first released on the Jubilee label.
  Fact 0.0: Mingus Three is also referred to as Trio.
  Fact 0.1: Mingus Three is an album by American bassist, composer and bandleader Charles Mingus.
  Fact 0.2: Mingus Three features pianist Hampton Hawes.
  Fact 0.3: Mingus Three features drummer Dannie Richmond.
  Fact 0.4: Mingus Three was recorded in 1957.
  Fact 0.5: Mingus Three was first released on the Jubilee label.
Sentence 1: Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi (97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
  Fact 1.0: Tucson is a city.
  Fact 1.1: Tucson is the county seat of Pima County, Arizona, United States.
  Fact 1.2: Tucson is home to the University of Arizona.
  Fact 1.3: The 2010 United States Census put the population of Tucson at 520,116.
  Fact 1.4: The 2013 estimated population of the Tucson metropolitan statistical area (MSA) was 996,544.
  Fact 1.5: The Tucson MSA forms part of the larger Tucson-Nogales combined statistical area (CSA).
  Fact 1.6: The Tucson-Nogales CSA had a total population of 980,263 as of the 2010 Census.
  Fact 1.7: Tucson is the second-largest populated city in Arizona, behind Phoenix.
  Fact 1.8: Phoenix and Tucson both anchor the Arizona Sun Corridor.
  Fact 1.9: Tucson is located 108 miles (174 km) southeast of Phoenix.
  Fact 1.10: Tucson is located 60 mi (97 km) north of the U.S.-Mexico border.
  Fact 1.11: Tucson is the 33rd largest city in the United States.
  Fact 1.12: Tucson is the 59th largest metropolitan area in the United States.
  Fact 1.13: Roughly 150 Tucson companies are involved in the design and manufacture of optics and optoelectronics systems.
  Fact 1.14: The Tucson optics companies earn Tucson the nickname Optics Valley.
Sentence 2: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 2.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 2.1: The revived race was held on Saturday night under the lights.
  Fact 2.2: Phoenix is long considered a popular Indy car track.
  Fact 2.3: Phoenix has a rich history of open wheel races.
  Fact 2.4: Phoenix open wheel races include a spectacular crash involving Johnny Rutherford in 1980.
  Fact 2.5: Phoenix open wheel races include the final career victory for Indy legend Mario Andretti in 1993.
Sentence 3: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 3.0: Charles Mingus was born in Nogales, Arizona.
  Fact 3.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 3.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 3.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 3.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 3.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 3.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 3.7: Charles Mingus's ancestors included German American, African American, and Native American people.

Retrieved items:
<item 1>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 1>

<item 2>
A Modern Jazz Symposium of Music and Poetry
A Modern Jazz Symposium of Music and Poetry is an album by jazz bassist Charles Mingus. In spite of the title, the album does not contain any poetry. "Scenes in
the City", however, includes narration performed by Mel Stewart and written by actor Lonne Elder with assistance from Langston Hughes. The composition "Duke's
Choice" re-appears, in updated form, as "I X Love" on the 1963 album "Mingus Mingus Mingus Mingus Mingus". "Nouroog", "Duke's Choice" and "Slippers" form the
basis of the suite "Open Letter to Duke" on "Mingus Ah Um".
</item 2>

<item 3>
Mingus Plays Piano
Mingus Plays Piano is a 1963 solo jazz album by Charles Mingus. The album is notable for Mingus's departure from his usual role as composer and double-bassist
in ensemble recordings, instead playing piano without any additional musicians.
</item 3>

<item 4>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 4>

<item 5>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 5>

<item 6>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 6>

<item 7>
Mingus Three
Mingus Three (also referred to as Trio) is an album by American bassist, composer and bandleader Charles Mingus with pianist Hampton Hawes and drummer Dannie
Richmond which was recorded in 1957 and first released on the Jubilee label.
</item 7>

<item 8>
Jazz Portraits: Mingus in Wonderland
Jazz Portraits: Mingus in Wonderland is a live album by jazz bassist and composer Charles Mingus recorded in 1959 and released on the United Artists label. The
original release was titled Jazz Portraits and a subsequent edition titled Wonderland.
</item 8>

<item 9>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 9>

<item 10>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 10>
=== END ITEM id=e194130974be724c ===

=== ITEM id=f240f0840ddf6c63 ===
Gold sentences and facts:
Sentence 0: Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years later.
  Fact 0.0: Newport News is included in the Hampton Roads metropolitan area.
  Fact 0.1: Newport News is at the southeastern end of the Virginia Peninsula.
  Fact 0.2: Newport News is on the northern shore of the James River.
  Fact 0.3: The James River extends southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point.
  Fact 0.4: Newport News Point is on the harbor of Hampton Roads.
  Fact 0.5: The area now known as Newport News was once a part of Warwick County.
  Fact 0.6: Warwick County was one of the eight original shires of Virginia.
  Fact 0.7: Warwick County was formed by the House of Burgesses in the British Colony of Virginia.
  Fact 0.8: Warwick County was formed by order of King Charles I in 1634.
  Fact 0.9: Warwick County was largely composed of farms and undeveloped land until almost 250 years later.
Sentence 1: Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not settled until 1893, when their dispute was brought to the U.S. Supreme Court.
  Fact 1.0: Virginia has a total area, including water, making it the 35th-largest state by area.
  Fact 1.1: Virginia is bordered to the north and east by Maryland and Washington, D.C.
  Fact 1.2: Virginia is bordered to the east by the Atlantic Ocean.
  Fact 1.3: Virginia is bordered to the south by North Carolina.
  Fact 1.4: Virginia is bordered to the southwest by Tennessee.
  Fact 1.5: Virginia is bordered to the west by Kentucky.
  Fact 1.6: Virginia is bordered to the north and west by West Virginia.
  Fact 1.7: Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River.
  Fact 1.8: The southern border of Virginia is defined as the 36° 30′ parallel north.
  Fact 1.9: Surveyor error led to deviations in the southern border of as much as three arcminutes.
  Fact 1.10: The border with Tennessee was not settled until 1893.
  Fact 1.11: The border dispute with Tennessee was brought to the U.S. Supreme Court.
Sentence 2: Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to expand.
  Fact 2.0: Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland Basin, Hebrides, Outer Moray Firth and Denmark.
  Fact 2.1: The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras.
  Fact 2.2: Pangea began to rift around 200 million years ago.
  Fact 2.3: Pangea had three major phases of breakup.
  Fact 2.4: The first major phase of Pangea's breakup began in the Early - Middle Jurassic, taking place between North America and Africa.
  Fact 2.5: The second major phase of Pangea's breakup began in the Early Cretaceous.
  Fact 2.6: The South Atlantic Ocean opened around 140 million years ago as Africa separated from South America.
  Fact 2.7: About the same time, India separated from Antarctica and Australia, forming the central Indian Ocean.
  Fact 2.8: The final major phase of Pangea's breakup occurred in the early Cenozoic.
  Fact 2.9: In the final major phase of breakup, Laurentia separated from Eurasia.
  Fact 2.10: As the two plates broke free from each other, the Atlantic Ocean continued to expand.
Sentence 3: The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C., Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
  Fact 3.0: The Richmond area has two railroad stations served by Amtrak.
  Fact 3.1: Each Richmond-area Amtrak station receives regular service from north of Richmond, including Washington, D.C., Philadelphia, and New York.
  Fact 3.2: The Staples Mill Road Station is suburban.
  Fact 3.3: The Staples Mill Road Station is located on a major north-south freight line.
  Fact 3.4: The Staples Mill Road Station receives all service to and from all points south, including Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida.
  Fact 3.5: Main Street Station is Richmond's only railway station located within the city limits.
  Fact 3.6: Main Street Station is historic.
  Fact 3.7: Main Street Station was renovated in 2004.
  Fact 3.8: As of 2010, Main Street Station only receives trains headed to and from Newport News and Williamsburg.
  Fact 3.9: Main Street Station's track layout is the reason it only receives trains to and from Newport News and Williamsburg.
  Fact 3.10: As a result, the Staples Mill Road station receives more trains than Main Street Station.
  Fact 3.11: As a result, the Staples Mill Road station serves more passengers overall.

Retrieved items:
<item 1>
History of the New York City Subway
The first underground line opened on October 27, 1904, almost 35 years after the opening of the first elevated line in New York City, which became the IRT Ninth
Avenue Line. By the time the first subway opened, the lines had been consolidated into two privately owned systems, the Brooklyn Rapid Transit Company (BRT,
later Brooklyn -- Manhattan Transit Corporation, BMT) and the Interborough Rapid Transit Company (IRT). Many present lines were built under the Dual Contracts,
and after 1913, all lines built for the IRT and most other lines built or improved for the BRT were built by the city and leased to the companies. The first
line of the city - owned and operated Independent Subway System (IND) opened in 1932; this system was intended to compete with the private systems and allow
some of the elevated railways to be torn down, but kept within the core of the City due to the low amount of startup capital provided to the municipal Board of
Transportation, the later MTA, by the state. This required it to be run ``at cost '', necessitating fares up to double the five - cent fare popular at the time.
</item 1>

<item 2>
History of the New York City Subway
The first underground line opened on October 27, 1904, almost 35 years after the opening of the first elevated line in New York City, which became the IRT Ninth
Avenue Line. By the time the first subway opened, the lines had been consolidated into two privately owned systems, the Brooklyn Rapid Transit Company (BRT,
later Brooklyn -- Manhattan Transit Corporation, BMT) and the Interborough Rapid Transit Company (IRT). Many present lines were built under the Dual Contracts,
and after 1913, all lines built for the IRT and most other lines built or improved for the BRT were built by the city and leased to the companies. The first
line of the city - owned and operated Independent Subway System (IND) opened in 1932; this system was intended to compete with the private systems and allow
some of the elevated railways to be torn down. However, it was kept within the core of the city because of the low amount of startup capital provided to the
municipal Board of Transportation by the state. This required it to be run ``at cost '', necessitating fares up to double the five - cent fare popular at the
time.
</item 2>

<item 3>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 3>

<item 4>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 4>

<item 5>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 5>

<item 6>
Kensington Canal
The Kensington Canal was a canal, about two miles long, opened in 1828 in London from the River Thames on the parish boundary between Chelsea and Fulham, along
the line of Counter's Creek, to a basin near Warwick Road in Kensington. It had one lock near the Kensington Basin and wharves on the Fulham side, south of
Lillie bridge. It was not commercially successful, and was purchased by a railway company, which laid a line along the route of the canal on the Fulham side. A
second railway line followed in the filled-in littoral of the canal, thus one became London Underground's Wimbledon branch and the other, the West London Line.
</item 6>

<item 7>
Metropolitan Avenue/Lorimer Street station
Metropolitan Avenue/Lorimer Street is an underground New York City Subway station complex shared by the BMT Canarsie Line and the IND Crosstown Line. Located in
the Williamsburg neighborhood of Brooklyn, the complex is served by the G and L trains at all times.
</item 7>

<item 8>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 8>

<item 9>
Oslo West Station
Oslo West Station () or Oslo V, is a former railway station located in Vika in Oslo, Norway. It was the terminus of the Drammen Line between 1872 and 1980,
until the Oslo Tunnel opened. The station remained in use until 1989, when all traffic was moved to the new Oslo Central Station. Until its closure it was the
main station for trains on the Sørland Line, the Drammen Line and the Vestfold Line. There was no passenger rail connection to Oslo Ø, the eastern station that
served the eastern lines and trains to Bergen. The only connection was the Oslo Port Line that went partially through some of the most trafficked streets in
Oslo.
</item 9>

<item 10>
Atlantic City, New Jersey
By 1878, because of the growing popularity of the city, one railroad line could no longer keep up with demand. Soon, the Philadelphia and Atlantic City Railway
was also constructed to transport tourists to Atlantic City. At this point massive hotels like The United States and Surf House, as well as smaller rooming
houses, had sprung up all over town. The United States Hotel took up a full city block between Atlantic, Pacific, Delaware, and Maryland Avenues. These hotels
were not only impressive in size, but featured the most updated amenities, and were considered quite luxurious for their time.
</item 10>
=== END ITEM id=f240f0840ddf6c63 ===

=== ITEM id=282c74a6a2339bcb ===
Gold sentences and facts:
Sentence 0: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of the first successful self-loading rifles in service.
  Fact 0.0: The ZH-29 was a semi-automatic rifle.
  Fact 0.1: The ZH-29 was developed in Czechoslovakia during the late 1920s.
  Fact 0.2: The ZH-29 was used by the Chinese National Revolutionary Army.
  Fact 0.3: The ZH-29 is one of the first successful self-loading rifles in service.
Sentence 1: In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.[citation needed]
  Fact 1.0: In the American Old West, policing was often of very poor quality.
  Fact 1.1: The Army often provided some policing alongside poorly resourced sheriffs.
  Fact 1.2: The Army also worked with temporarily organized posses.
  Fact 1.3: Public organizations in the American Old West were supplemented by private contractors.
  Fact 1.4: The Pinkerton National Detective Agency was a notable private contractor in the American Old West.
  Fact 1.5: The Pinkerton Agency was hired by individuals, businessmen, local governments, and the federal government.
  Fact 1.6: At its height, the Pinkerton Agency's numbers exceeded those of the United States Army.
Sentence 2: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 2.0: In 1968, Tito offered Czechoslovak leader Alexander Dubcek to fly to Prague on three hours notice if Dubcek needed help facing down the Soviets.
  Fact 2.1: In April 1969, Tito removed generals Ivan Gosnjak and Rade Hamovic in the aftermath of the invasion of Czechoslovakia.
  Fact 2.2: Tito removed those generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 3: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 3.0: Because of its neutrality, Yugoslavia was often rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 3.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 3.2: One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet.
  Fact 3.3: Yugoslavia was one of many countries that severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 3.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes.
  Fact 3.5: One such regime was Guatemala under Kjell Eugenio Laugerud Garcia.

Retrieved items:
<item 1>
Police
In the American Old West, policing was often of very poor quality.[citation needed] The Army often provided some policing alongside poorly resourced sheriffs
and temporarily organized posses.[citation needed] Public organizations were supplemented by private contractors, notably the Pinkerton National Detective
Agency, which was hired by individuals, businessmen, local governments and the federal government. At its height, the Pinkerton Agency's numbers exceeded those
of the United States Army.[citation needed]
</item 1>

<item 2>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 2>

<item 3>
Canadian Armed Forces
At the end of the Second World War, Canada possessed the fourth-largest air force and fifth-largest naval surface fleet in the world, as well as the largest
volunteer army ever fielded. Conscription for overseas service was introduced only near the end of the war, and only 2,400 conscripts actually made it into
battle. Originally, Canada was thought to have had the third-largest navy in the world, but with the fall of the Soviet Union, new data based on Japanese and
Soviet sources found that to be incorrect.
</item 3>

<item 4>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 4>

<item 5>
Qing dynasty
Early during the Taiping Rebellion, Qing forces suffered a series of disastrous defeats culminating in the loss of the regional capital city of Nanjing in 1853.
Shortly thereafter, a Taiping expeditionary force penetrated as far north as the suburbs of Tianjin, the imperial heartlands. In desperation the Qing court
ordered a Chinese official, Zeng Guofan, to organize regional and village militias into an emergency army called tuanlian. Zeng Guofan's strategy was to rely on
local gentry to raise a new type of military organization from those provinces that the Taiping rebels directly threatened. This new force became known as the
Xiang Army, named after the Hunan region where it was raised. The Xiang Army was a hybrid of local militia and a standing army. It was given professional
training, but was paid for out of regional coffers and funds its commanders — mostly members of the Chinese gentry — could muster. The Xiang Army and its
successor, the Huai Army, created by Zeng Guofan's colleague and mentee Li Hongzhang, were collectively called the "Yong Ying" (Brave Camp).
</item 5>

<item 6>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 6>

<item 7>
Dwight D. Eisenhower
In late 1954, Gen. J. Lawton Collins was made ambassador to "Free Vietnam" (the term South Vietnam came into use in 1955), effectively elevating the country to
sovereign status. Collins' instructions were to support the leader Ngo Dinh Diem in subverting communism, by helping him to build an army and wage a military
campaign. In February 1955, Eisenhower dispatched the first American soldiers to Vietnam as military advisors to Diem's army. After Diem announced the formation
of the Republic of Vietnam (RVN, commonly known as South Vietnam) in October, Eisenhower immediately recognized the new state and offered military, economic,
and technical assistance.
</item 7>

<item 8>
Korean War
In contrast, the ROK Army defenders were relatively unprepared and ill-equipped. In South to the Naktong, North to the Yalu (1961), R.E. Appleman reports the
ROK forces' low combat readiness as of 25 June 1950. The ROK Army had 98,000 soldiers (65,000 combat, 33,000 support), no tanks (they had been requested from
the U.S. military, but requests were denied), and a 22-piece air force comprising 12 liaison-type and 10 AT6 advanced-trainer airplanes. There were no large
foreign military garrisons in Korea at the time of the invasion, but there were large U.S. garrisons and air forces in Japan.
</item 8>

<item 9>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 9>

<item 10>
ZH-29
The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of
the first successful self-loading rifles in service.
</item 10>
=== END ITEM id=282c74a6a2339bcb ===

=== ITEM id=276521d115090053 ===
Gold sentences and facts:
Sentence 0: Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation forces in 1942.
  Fact 0.0: Marshall Islands International Airport is also known as Amata Kabua International Airport.
  Fact 0.1: Marshall Islands International Airport is located in the western part of Rairok.
  Fact 0.2: The airport is located on the south side of Majuro Atoll.
  Fact 0.3: Majuro Atoll is the capital of the Republic of the Marshall Islands.
  Fact 0.4: The airport was built during World War II (1943).
  Fact 0.5: The airport was built on Anenelibw and Lokojbar islets.
  Fact 0.6: The airport replaced Majuro Airfield.
  Fact 0.7: Majuro Airfield was a coral-surfaced airstrip at Delap Island.
  Fact 0.8: Majuro Airfield was near the eastern end of Majuro Atoll.
  Fact 0.9: Majuro Airfield was originally constructed by Japanese occupation forces in 1942.
Sentence 1: Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro, with the first mosque opening in the capital in September 2012.
  Fact 1.0: The United Church of Christ (formerly Congregational) is a major religious group in the Marshall Islands with 51.5% of the population.
  Fact 1.1: The Assemblies of God is a major religious group in the Marshall Islands with 24.2% of the population.
  Fact 1.2: The Roman Catholic Church has 8.4% of the population of the Marshall Islands.
  Fact 1.3: The Church of Jesus Christ of Latter-day Saints (Mormons) has 8.3% of the population of the Marshall Islands.
  Fact 1.4: Bukot Nan Jesus (also known as Assembly of God Part Two) has 2.2% of the population of the Marshall Islands.
  Fact 1.5: Baptists have 1.0% of the population of the Marshall Islands.
  Fact 1.6: Seventh-day Adventists have 0.9% of the population of the Marshall Islands.
  Fact 1.7: Full Gospel has 0.7% of the population of the Marshall Islands.
  Fact 1.8: The Baha'i Faith has 0.6% of the population of the Marshall Islands.
  Fact 1.9: Persons without any religious affiliation account for a very small percentage of the population of the Marshall Islands.
  Fact 1.10: A small community of Ahmadiyya Muslims is based in Majuro.
  Fact 1.11: The first Ahmadiyya mosque in Majuro opened in the capital in September 2012.

Retrieved items:
<item 1>
Incheon International Airport
The airport opened for business in early 2001 to replace the older Gimpo International Airport, which now serves mostly domestic destinations plus shuttle
flights to alternate airports in China, Japan, and Taiwan.
</item 1>

<item 2>
Kuala Lumpur International Airport
Kuala Lumpur International Airport (KLIA) (Malay: Lapangan Terbang Antarabangsa Kuala Lumpur) (IATA: KUL, ICAO: WMKK) is Malaysia's main international airport
and one of the major airports in South East Asia. It is located in Sepang district of Selangor, approximately 45 kilometres (28 mi) south of Kuala Lumpur city
centre and serves the Greater Klang Valley conurbation.
</item 2>

<item 3>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 3>

<item 4>
Dome of the Rock
It was initially completed in 691 CE at the order of Umayyad Caliph Abd al - Malik during the Second Fitna, built on the site of the Roman temple of Jupiter
Capitolinus, which had in turn been built on the site of the Second Jewish Temple, destroyed during the Roman Siege of Jerusalem in 70 CE. The original dome
collapsed in 1015 and was rebuilt in 1022 -- 23. The Dome of the Rock is in its core one of the oldest extant works of Islamic architecture.
</item 4>

<item 5>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 5>

<item 6>
Ofu Airport
Ofu Airport is a public airport located one mile (2 km) southeast of the village of Ofu on the island of Ofu in American Samoa, an unincorporated territory of
the United States. This airport is publicly owned by Government of American Samoa.
</item 6>

<item 7>
Paamiut Airport
Paamiut Airport () is an airport located northeast of Paamiut, a town in the Sermersooq municipality in southwestern Greenland. It was built in 2007, replacing
the old heliport. It is the only airport between Nuuk and Narsarsuaq capable of serving STOL aircraft of Air Greenland.
</item 7>

<item 8>
Dubai International Airport
Dubai International Airport has three terminals. Terminal 1 has one concourse (concourse D), Terminal 2 is set apart from the other two main buildings and
Terminal 3 is divided into Concourse A, B, and C. The cargo terminal is capable of handling 3 million tonnes of cargo annually and a general aviation terminal
(GAT) is close by.
</item 8>

<item 9>
Portimão Airport
Portimão Airport is a small airport in "Montes de Alvor", near the city of Portimão in Algarve, Portugal. The airport has one single short asphalt runway in the
11/29 direction and is mainly used by general aviation, with parachuting being common from the airfield.
</item 9>

<item 10>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 10>

<item 11>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 11>

<item 12>
Kashi Vishwanath Temple
The temple has been referred to in Hindu scriptures for a very long time as a central part of worship in the Shaiva philosophy. It has been destroyed and
re-constructed a number of times in history. The last structure was demolished by Aurangzeb, the sixth Mughal emperor who constructed the Gyanvapi Mosque on its
site. The current structure was built on an adjacent site by the Maratha ruler, Ahilya Bai Holkar of Indore in 1780.
</item 12>

<item 13>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 13>

<item 14>
Milingimbi Airport
Milingimbi Airport is an airport located east northeast of Milingimbi on Milingimbi Island, Northern Territory in Australia. The airport received funding for
security upgrades in 2006.
</item 14>

<item 15>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 15>

<item 16>
Mumbai
The Chhatrapati Shivaji International Airport (formerly Sahar International Airport) is the main aviation hub in the city and the second busiest airport in
India in terms of passenger traffic. It handled 36.6 million passengers and 694,300 tonnes of cargo during FY 2014–2015. An upgrade plan was initiated in 2006,
targeted at increasing the capacity of the airport to handle up to 40 million passengers annually and the new terminal T2 was opened in February 2014.The
proposed Navi Mumbai International airport to be built in the Kopra-Panvel area has been sanctioned by the Indian Government and will help relieve the
increasing traffic burden on the existing airport.The Juhu Aerodrome was India's first airport, and now hosts the Bombay Flying Club and a heliport operated by
state-owned Pawan Hans.
</item 16>

<item 17>
Calicut International Airport
Calicut International Airport , also known as Karipur Airport, is an international airport serving the cities of Kozhikode and Malappuram in Kerala, India. The
airport opened on 13 April 1988. It is located in Karipur, about from Kozhikode and from Malappuram. The airport serves as an operating base for Air India
Express. It was the twelfth-busiest airport in India in terms of overall passenger traffic. It is the third-busiest airport in Kerala after Kochi and
Thiruvananthapuram. It was given international airport status on 2 February 2006.
</item 17>

<item 18>
Hong Kong Maritime Museum
Hong Kong Maritime Museum is a non-profit educational institution funded by the international shipping community and the government in Hong Kong. It is located
at Central Pier 8, Hong Kong. The museum was reopened to the public in February 2013.
</item 18>

<item 19>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 19>

<item 20>
Ixtoc-Alfa
Ixtoc-Alfa is a counter-terrorism base created by the Mexican Navy for the purpose of preventing terrorist attacks on the country's Gulf of Mexico oilfields. It
was first opened on 22 December 2003.
</item 20>

<item 21>
Al-Aqsa Mosque
Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa
and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque
sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition
prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism.
Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey.
</item 21>

<item 22>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 22>

<item 23>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 23>

<item 24>
Mohammed V International Airport
Mohammed V International Airport (; , ; Berber: ⴰⵣⴰⴳⵯⵣ ⴰⴳⵔⵖⵍⴰⵏ ⵎⵓⵃⵎⵎⴷ ⵡⵙ5; ) is an international airport serving Casablanca, Morocco. Located in Nouaceur
Province, it is operated by ONDA (). With just under 8 million passengers passing through the airport in 2014, it was the busiest airport in Morocco and the
fourth busiest in Africa. In August 2014, ONDA reported a year-on-year increase of 7.28% passenger traffic, to 918,238. The airport serves as hub for Royal Air
Maroc, Jetairfly, Air Arabia Maroc and RAM Express. It is named after King Mohammed V of Morocco.
</item 24>

<item 25>
John Wayne Airport
All three terminals, A, B and C, are within the same Thomas F. Riley building and security screened passengers can move "airside" between all terminal areas.
Security screening lanes exist in all three terminals adjacent to check in. All security screening areas also have a "fast track" lane for first class and elite
frequent fliers along with full TSA Pre Check availability based on TSA defined schedules. Switching between terminals indoors before security "landside" is
also possible, the check in counter areas between all three terminals have connecting walkways to allow access between all terminals. Complimentary Wi-Fi is
provided in all three terminals.
</item 25>

<item 26>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 26>

<item 27>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 27>

<item 28>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 28>

<item 29>
Hong Kong International Airport
Hong Kong International Airport (IATA: HKG, ICAO: VHHH) is the main airport in Hong Kong. It is located on the island of Chek Lap Kok, which largely comprises
land reclaimed for the construction of the airport itself. The airport is also colloquially known as Chek Lap Kok Airport (赤鱲角機場), to distinguish it from its
predecessor, the closed Kai Tak Airport.
</item 29>

<item 30>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 30>

<item 31>
Indira Gandhi International Airport
Terminal 1A was built in the late 1980s to cater to Indian Airlines. It had to be refurbished after a fire gutted the interiors and DIAL significantly upgraded
the terminal. It was used by Air India for its airbus operations until it shifted to the new Terminal 3 on 11 November 2010. The terminal is now closed and is
expected to be torn down on the completion of newer terminals.
</item 31>

<item 32>
Graz Airport
In early 21st century, the number of passengers exceeded the 750,000-mark and in 2004 was just below 900,000. This led to the final extension of the current
terminal building in 2003 and the construction of a second terminal in 2005.
</item 32>

<item 33>
Cochin International Airport
With over 2 million sq ft in area, the airport's Terminal 3 is India's fourth largest terminal. On 18 August 2015, Cochin International Airport became the
world's first fully solar powered airport with the inauguration of a dedicated solar plant.
</item 33>

<item 34>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 34>

<item 35>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 35>

<item 36>
Mosque of al-Zahir Baybars
The Mosque of al-Zahir Baybars is a mosque built in Cairo, Egypt by the Mamluk Sultan al-Zahir Baybars al-Bunduqdari (r. 1260-1277).
</item 36>

<item 37>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 37>

<item 38>
Muhammad's first revelation
Muhammad's first revelation was an event described in Islam as taking place in 610 AD, during which the Islamic prophet, Muhammad was visited by the archangel
Jibrīl, who revealed to him the beginnings of what would later become the Quran. The event took place in a cave called Hira, located on the mountain Jabal an -
Nour, near Mecca.
</item 38>

<item 39>
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 39>

<item 40>
Casa Verona's Mosque
Casa Verona's Mosque is a mosque in the Muthialpet area of Georgetown in Chennai, India. It is one of the oldest mosques in the city and was constructed by Casa
Verona, a "dubash" of the British East India Company.
</item 40>

<item 41>
Seoul
Incheon International Airport, opened in March 2001 in Yeongjong island, is now responsible for major international flights. Incheon International Airport is
Asia's eighth busiest airport in terms of passengers, the world's fourth busiest airport by cargo traffic, and the world's eighth busiest airport in terms of
international passengers in 2014. In 2016, 57,765,397 passengers used the airport.
</item 41>

<item 42>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 42>

<item 43>
Tuvalu
During the Pacific War Funafuti was used as a base to prepare for the subsequent seaborn attacks on the Gilbert Islands (Kiribati) that were occupied by
Japanese forces. The United States Marine Corps landed on Funafuti on 2 October 1942 and on Nanumea and Nukufetau in August 1943. The Japanese had already
occupied Tarawa and other islands in what is now Kiribati, but were delayed by the losses at the Battle of the Coral Sea. The islanders assisted the American
forces to build airfields on Funafuti, Nanumea and Nukufetau and to unload supplies from ships. On Funafuti the islanders shifted to the smaller islets so as to
allow the American forces to build the airfield and to build naval bases and port facilities on Fongafale.
</item 43>

<item 44>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 44>

<item 45>
Marshall Islands International Airport
Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro
Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced
Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation
forces in 1942.
</item 45>

<item 46>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 46>

<item 47>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 47>

<item 48>
Tuvalu
A Naval Construction Battalion (Seabees) built a sea plane ramp on the lagoon side of Fongafale islet for seaplane operations by both short and long range
seaplanes and a compacted coral runway was also constructed on Fongafale, with runways also constructed to create Nanumea Airfield and Nukufetau Airfield. USN
Patrol Torpedo Boats (PTs) were based at Funafuti from 2 November 1942 to 11 May 1944.
</item 48>

<item 49>
Miami
Construction is currently underway on the Miami Intermodal Center and Miami Central Station, a massive transportation hub servicing Metrorail, Amtrak, Tri-Rail,
Metrobus, Greyhound Lines, taxis, rental cars, MIA Mover, private automobiles, bicycles and pedestrians adjacent to Miami International Airport. Completion of
the Miami Intermodal Center is expected to be completed by winter 2011, and will serve over 150,000 commuters and travelers in the Miami area. Phase I of Miami
Central Station is scheduled to begin service in the spring of 2012, and Phase II in 2013.
</item 49>

<item 50>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 50>
=== END ITEM id=276521d115090053 ===
