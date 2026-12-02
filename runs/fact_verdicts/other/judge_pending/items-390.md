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

=== ITEM id=f2c2e8ce106e7dce ===
Gold sentences and facts:
Sentence 0:  It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
  Fact 0.0: The area occupies 40 km (15 sq mi).
  Fact 0.1: The area extends into each of the six municipalities on the island.
Sentence 1: Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the fifth largest in Spain's national parks system.
  Fact 1.0: Sierra de Guadarrama National Park is a national park in Spain.
  Fact 1.1: The Spanish name of Sierra de Guadarrama National Park is Parque Nacional de la Sierra de Guadarrama.
  Fact 1.2: Sierra de Guadarrama National Park covers nearly 34,000 hectares.
  Fact 1.3: Sierra de Guadarrama National Park is the fifth largest in Spain's national parks system.

Retrieved items:
<item 1>
Enagás
Enagás, S.A. (] , originally an initialism for Empresa Nacional del Gas) is a Spanish energy company and European TSO, which owns and operates the nation's gas
grid.

 The firm also owns four liquefied natural gas regasification terminals in the country, at Huelva, Barcelona, Cartagena and Gijon.

 In addition, it owns 50% of the plant BBG (Bilbao) and 100% of Gascan.

 The chairman of Enagás is Antonio Llardén Carratalá and his Chief Executive Officer is Marcelino Oreja Arburúa.

 The firm's headquarters are located in Madrid.

 Apart from Spain, Enagás has presence in Mexico, Perú, Chile, Sweden and in the Trans Adriatic Pipeline (TAP) European project.
</item 1>

<item 2>
Great Smoky Mountains National Park
Great Smoky Mountains National Park is a United States National Park and UNESCO World Heritage Site that straddles the ridgeline of the Great Smoky Mountains,
part of the Blue Ridge Mountains, which are a division of the larger Appalachian Mountain chain.

 The border between Tennessee and North Carolina runs northeast to southwest through the centerline of the park.

 It is the most visited national park in the United States with over 11.3 million recreational visitors in 2016.

 On its route from Maine to Georgia, the Appalachian Trail also passes through the center of the park.

 The park was chartered by the United States Congress in 1934 and officially dedicated by President Franklin Delano Roosevelt in 1940.
</item 2>

<item 3>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 3>

<item 4>
Forests of Mara and Mondrem
The Forests of Mara and Mondrem were adjacent medieval forests in Cheshire, England, which in the 11th century extended to over 60 sqmi , stretching from the
Mersey in the north almost to Nantwich in the south, and from the Gowy in the west to the Weaver in the east.

 Mara and Mondrem were a hunting forest of the Norman Earls of Chester, established soon after 1071 by the first earl, Hugh d'Avranches.

 They might earlier have been an Anglo-Saxon hunting forest.

 Game included wild boar, and red, fallow and roe deer.
</item 4>

<item 5>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 5>

<item 6>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 6>

<item 7>
Ghorahi
Ghorahi (Nepali: घोराही उपमहानगरपालिका) is the largest sub-metropolitan and seventh largest city of Nepal.

 The city (formerly Tribhuvannagar) lies in Province no 5 in Mid-Western part of Nepal .

It is the largest city of Dang Deukhuri District of southwest Nepal.

 Located in the Inner Terai region, it lies 413 kilometres (257 mi) south-west of Nepal's capital Kathmandu and is one of the "Counter Magnets" being developed
as an alternative centre of growth to help ease the migration and population explosion in the Kathmandu metropolitan area.It is the largest city of Rapti Region
and is surrounded by the Sivalik in the south and Mahabharat range of Hills in the north.
</item 7>

<item 8>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 8>

<item 9>
2011 Pan American Games
The 2011 Pan American Games, officially the XVI Pan American Games, was an international multi-sport event that was held from October 14–30, 2011, in
Guadalajara, Jalisco, Mexico.

 Some events were held in the nearby cities of Ciudad Guzmán, Puerto Vallarta, Lagos de Moreno and Tapalpa.

 It was the largest multi-sport event of 2011, with approximately 6,000 athletes from 42 nations participating in 36 sports.

 Both the Pan American and Parapan American Games were organized by the Guadalajara 2011 Organizing Committee (COPAG).

 The 2011 Pan American Games were the third Pan American Games hosted by Mexico (the first country to do so) and the first held in the state of Jalisco.

 Previously, Mexico hosted the 1955 Pan American Games and the 1975 Pan American Games, both in Mexico City.

 The 2011 Parapan American Games were held 20 days after the Pan American Games have ended.
</item 9>

<item 10>
Badiar National Park
Badiar National Park (French: "Parc National du Badiar" ) is a national park in Guinea, on the border with Senegal and contiguous with Senegal's much larger
Niokolo-Koba National Park.

 It was established on 30 May 1985 (by ordonnance N°124/PRG/85), partly in response to Senegal's concern about poaching in Niokolo-Koba National Park.

 Badiar is an International Union for Conservation of Nature Category II park.
</item 10>

<item 11>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 11>

<item 12>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 12>

<item 13>
North Cascades National Park
North Cascades National Park is a U.S. National Park located in the state of Washington.

 The park is the largest of the three National Park Service units that comprise the North Cascades National Park Service Complex.

 Several national wilderness areas and British Columbia parkland adjoin the National Park.

 The park features rugged mountain peaks and protects portions of the North Cascades range.
</item 13>

<item 14>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 14>

<item 15>
Phawngpui National Park
Phawngpui National Park or Phawngpui Blue Mountain National Park is one of the two national parks of India in Mizoram, the other and the larger being Murlen
National Park.

 It is about 300 km from the main city Aizawl, located in the Lawngtlai district, towards the southeast of Mizoram and relatively close to Burma.

 It bears the name of the mountain Phawngpui, often called the Blue Mountain of Mizoram, which is the highest mountain peak in the state, reaching 2,157 m asl.

 The national park covers the entire mountain along with the surrounding reserve forest.
</item 15>

<item 16>
Golf La Moraleja
It has 6,000 shareholder members.

 In 2013 it was voted the best golf course in Spain by Deporte & Business and in 2014, La Moraleja 3 was voted the second best golf course in Spain by the
American magazine Golf Digest.

 The Club has hosted competitions such as the World Cup of Golf, the Spanish Open or the Paddle Tennis World Championship.
</item 16>

<item 17>
Golf La Moraleja
Golf La Moraleja is one of Spain’s most important clubs.

 It is the largest Spanish golf club for its number of its holes and the largest in Europe located in a metropolitan area.

 Founded in 1973, it currently has four 18-hole golf courses, all rated par 72, designed by Jack Nicklaus.

 It also contains a 9-hole short course, 8 tennis courts, 12 paddle tennis courts, 2 squash courts, one covered and three open-air swimming pools, a gym and a
spa.

 Added to these are two clubhouses, a children’s chalet and a tennis clubhouse (on 1 and 2 courses), plus a prebuilt modular clubhouse for courses 3 and 4.

 Courses 1 and 2 are located at La Moraleja residential estate (Alcobendas, Madrid).

 Courses 3 and 4 are located in the municipality of Algete.

 It has 6,000 shareholder members.
</item 17>

<item 18>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska.

 It is the northernmost national park in the U.S. (the entirety of the park lies north of the Arctic Circle) and the second largest at 8,472,506 acres ,
slightly larger in area than Belgium.

 The park consists primarily of portions of the Brooks Range of mountains.

 It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park and preserve two years later in 1980 upon passage of
the Alaska National Interest Lands Conservation Act.

 A large part of the park is protected in the Gates of the Arctic Wilderness which covers 7,167,192 acre .

 The wilderness area adjoins the Noatak Wilderness Area and together they form the largest contiguous wilderness in the United States.
</item 18>

<item 19>
Pirin National Park
Pirin National Park (Bulgarian: Национален парк "Пирин" ) is a national park that encompasses the larger part of the Pirin Mountains in south-west Bulgaria,
spanning an area of 403.56 km2 .

 It is one of the three national parks in the country, the others being Rila National Park and Central Balkan National Park.

 The park was established in 1962 and its territory was expanded several times since then.

 Pirin National Park was declared a UNESCO World Heritage Site in 1983.

 The altitude varies from 950 m to 2,914 m at Vihren, Bulgaria's second highest summit and the Balkans' third.
</item 19>

<item 20>
Guadarrama National Park
Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the
fifth largest in Spain's national parks system.

 The Guadarrama mountain range ("Sistema Central") contains some ecologically valuable areas, located in the Community of Madrid and Castile and León (provinces
of Segovia and Ávila).

 The law that regulates the recently approved national park was published in the BOE in  26, 2013 (2013--) .
</item 20>
=== END ITEM id=f2c2e8ce106e7dce ===

=== ITEM id=786ba59293ca8bff ===
Gold sentences and facts:
Sentence 0:  They were first year members of the Mountain West Conference.
  Fact 0.0: They were first-year members of the Mountain West Conference.
Sentence 1: The Mountain West Conference (MW) is one of the collegiate athletic conferences affiliated with the National Collegiate Athletic Association (NCAA) Division I Football Bowl Subdivision (FBS) (formerly I-A).
  Fact 1.0: The Mountain West Conference (MW) is a collegiate athletic conference.
  Fact 1.1: The Mountain West Conference is one of the collegiate athletic conferences affiliated with the National Collegiate Athletic Association (NCAA).
  Fact 1.2: The Mountain West Conference is affiliated with the NCAA Division I Football Bowl Subdivision (FBS).
  Fact 1.3: The Football Bowl Subdivision (FBS) was formerly called I-A.

Retrieved items:
<item 1>
Hawaii Senate
The Hawaiʻi State Senate is the upper chamber of the Hawaii State Legislature.

 The senate consists of twenty-five members elected from an equal number of constituent districts across the islands.

 The senate is led by the President of the Senate, elected from the membership of the body, currently Ron Kouchi.

 The forerunner of the Hawaii State Senate during the government of the Kingdom of Hawaiʻ i was the House of Nobles originated in 1840.

 In 1894 the Constitution of the Republic of Hawaii renamed the upper house the present senate.

 Senators are elected to four-year terms and are not subject to term limits.

 Like most state legislatures in the United States, the Hawaii State Senate is a part-time body and senators often have active careers outside government.

 The lower chamber of the legislature is the Hawaiʻi House of Representatives.

 The membership of the Senate also elects additional officers to include the Senate Vice President, Senate Chief Clerk, Assistant Chief Clerk, Senate Sergeant
at Arms and Assistant Sergeant at Arms.
</item 1>

<item 2>
Women's National Collegiate Athletic Association
The Women's National Collegiate Athletic Association (WNCAA) is an athletic association in the Philippines exclusively for women.

 It was founded in 1970.

 Competition is divided into three divisions: Seniors for college students, Juniors for high school students, and Midgets for grade school and first year high
school students.

 Its men's counterpart is the Men's National Collegiate Athletic Association, founded in 2004.
</item 2>

<item 3>
2014–15 Iona Gaels men's basketball team
The 2014–15 Iona Gaels men's basketball team represented Iona College during the 2014–15 NCAA Division I men's basketball season.

 The Gaels, led by fifth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 26–9, 17–3 in MAAC play to finish win the MAAC regular season championship.

 They defeated Siena and Monmouth to advance to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament where they
lost in the first round to Rhode Island.
</item 3>

<item 4>
The entries span college and professional football, plus other athletics. Georgia Southern won six FCS titles, 10 SoCon championships, and the Sun Belt outright
in its 2014 FBS debut. Featured season records include Alabama (1997: 4–7; 1983: 8–4; 1906: 5–1; 1905: 6–4), Auburn’s inaugural team (1892: 2–2), and
Connecticut Aggies (189
</item 4>

<item 5>
2012–13 Iona Gaels men's basketball team
The 2012–13 Iona Gaels men's basketball team represented Iona College during the 2012–13 NCAA Division I men's basketball season.

 The Gaels, led by third year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 20–14, 11–7 in MAAC play to finish in a tie for fourth place.

 They were champions of the MAAC Tournament, defeating Manhattan in the championship game, to earn an automatic bid to the 2013 NCAA Tournament where they lost
in the second round to Ohio State.
</item 5>

<item 6>
2010–11 Iona Gaels men's basketball team
The 2010–11 Iona Gaels men's basketball team represented Iona College during the 2010–11 NCAA Division I men's basketball season.

 The Gaels, led by first year head coach Tim Cluess, played their home games at Hynes Athletics Center and are members of the Metro Atlantic Athletic
Conference.

 They finished the season 25–12, 13–5 in MAAC and lost in the championship game of the 2011 MAAC Men's Basketball Tournament to Saint Peter's.

 They were invited to the 2011 CollegeInsider.com Tournament where they advanced to the championship game before falling to Santa Clara.
</item 6>

<item 7>
2011–12 Wagner Seahawks men's basketball team
The 2011–12 Wagner Seahawks men's basketball team represented Wagner College during the 2011–12 NCAA Division I men's basketball season.

 The Seahawks, led by second year head coach Dan Hurley, played their home games at Spiro Sports Center and are members of the Northeast Conference.

 They finished the season 25–6, 15–3 in NEC play to finish in second place.

 They lost in the semifinals of the NEC Basketball Tournament to Robert Morris.

 Despite having 25 wins, the Seahawks did not accept an invitation to a post season tournament.
</item 7>

<item 8>
Wayne State Warriors football
The Wayne State Warriors football team is the college football team at Wayne State University in Detroit, Michigan.

 The Wayne State football team played their first game in October 1918.

 The Wayne State Warriors have competed in the Great Lakes Intercollegiate Athletic Conference since 1999 (and previously from 1975-1989), and are currently a
Division II member of the National Collegiate Athletic Association (NCAA).

 Wayne State plays their home games at Tom Adams Field at Wayne State Stadium.

 All Wayne State games are broadcast on WDTK radio.
</item 8>

<item 9>
2015–16 Iona Gaels men's basketball team
The 2015–16 Iona Gaels men's basketball team represented Iona College during the 2015–16 NCAA Division I men's basketball season.

 The Gaels, led by sixth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference (MAAC).

 They finished the season 22–11, 16–4 in MAAC play to finish in second place.

 They defeated Canisius, Siena, and Monmouth to be champions of the MAAC Tournament and earn the conference's automatic bid to the NCAA Tournament where, as a
#13 seed, they lost in the first round to Iowa State.
</item 9>

<item 10>
2016–17 Iona Gaels men's basketball team
The 2016–17 Iona Gaels men's basketball team represented Iona College during the 2016–17 NCAA Division I men's basketball season.

 The Gaels, led by seventh year head coach Tim Cluess, played their home games at the Hynes Athletic Center in New Rochelle, New York as members of the Metro
Atlantic Athletic Conference (MAAC).

 They finished the season 22–13, 12–8 in MAAC play to finish in a tie for third place.

 They defeated Rider, Saint Peter's and Siena to be champions of the MAAC Tournament.

 They received the MAAC's automatic bid to the NCAA Tournament where they lost in the First Round to Oregon.
</item 10>

<item 11>
1981 Cal Poly Pomona Broncos football team
The 1981 Cal Poly Pomona Broncos football team represented California State Polytechnic University, Pomona during the 1981 NCAA Division II football season.

 Cal Poly Pomona competed in the California Collegiate Athletic Association (CCAA).
</item 11>

<item 12>
2013–14 Iona Gaels men's basketball team
The 2013–14 Iona Gaels men's basketball team represented Iona College during the 2013–14 NCAA Division I men's basketball season.

 The Gaels, led by fourth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 22–11, 17–3 to win the MAAC regular season championship.

 They advanced to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season conference champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament
where they lost in the first round to Louisiana Tech.
</item 12>

<item 13>
Hawaii Rainbow Warriors baseball
The Hawaii Rainbow Warriors baseball team is a varsity intercollegiate athletic team of the University of Hawaii at Manoa in Honolulu, Hawaii, United States.

 The team is a member of the Big West Conference, which is part of the National Collegiate Athletic Association's Division I.

 Hawaii's first baseball team was fielded in 1923.

 The team plays its home games at Les Murakami Stadium in Honolulu, Hawaii.

 The Rainbow Warriors are coached by Mike Trapasso.
</item 13>

<item 14>
2012–13 Wagner Seahawks men's basketball team
The 2012–13 Wagner Seahawks men's basketball team represented Wagner College during the 2012–13 NCAA Division I men's basketball season.

 The Seahawks were led by the youngest men's head coach in NCAA Division I, Bashir Mason, who was 28 when he was elevated from an assistant position in March
2012 following the departure of Dan Hurley for Rhode Island.

 The Seahawks played their home games at Spiro Sports Center and were members of the Northeast Conference.

 They finished the season 19–12, 12–6 in NEC play to finish in a three way tie for second place.

 They advanced to the semifinals of the Northeast Tournament where they lost to Long Island.

 For the second consecutive year, despite a winning record, Wagner choose not to participate in a post season tournament.
</item 14>

<item 15>
Men's National Collegiate Athletic Association
The Men's National Collegiate Athletic Association is an athletic association in the Philippines, and is the direct counterpart of the older Women's National
Collegiate Athletic Association (founded in 1970).

 The Men's National Collegiate Athletic Association (MNCAA) is exclusive for men.

 The MNCAA was founded in 2004.

 Competition is divided into three divisions: Seniors for college students, Juniors for high school students, and Midgets for grade school and first year high
school students.

 The competing sports of the tournament are Basketball, Volleyball, Futsal, Table Tennis, Badminton and Streetdance.
</item 15>

<item 16>
2012 Hawaii Warriors football team
The 2012 Hawaii Warriors football team represented the University of Hawaii at Manoa in the 2012 NCAA Division I FBS football season.

 They were led by first-year head coach Norm Chow and played their home games at Aloha Stadium.

 They were first year members of the Mountain West Conference.

 They finished the season 3–9, 1–7 in Mountain West play to finish in a tie for ninth place.
</item 16>

<item 17>
2011–12 Iona Gaels men's basketball team
The 2011–12 Iona Gaels men's basketball team represented Iona College during the 2011–12 NCAA Division I men's basketball season.

 The Gaels, led by second year head coach Tim Cluess, played their home games at the Hynes Athletic Center and are members of the Metro Atlantic Athletic
Conference.

 The Gaals were MAAC regular season champions but failed to win the MAAC Basketball Tournament after losing to Fairfield in the semifinals.

 They received an at–large bid to the 2012 NCAA Tournament where they lost to BYU in the "First Four" round.

 The Gaels led BYU by 25 points in the 2nd half.

 It was the largest comeback in NCAA Tournament history.
</item 17>

<item 18>
Mountain West Conference
The Mountain West Conference (MW) is one of the collegiate athletic conferences affiliated with the National Collegiate Athletic Association (NCAA) Division I
Football Bowl Subdivision (FBS) (formerly I-A).

 The MW officially began operations in July 1999.

 Geographically, the MW covers a broad expanse of the Western United States, with member schools located in California, Colorado, Hawaii, Idaho, Nevada, New
Mexico, Utah, and Wyoming.

 Craig Thompson has served as Commissioner of the MW since its founding in 1999.
</item 18>

<item 19>
West Alabama Tigers football
The West Alabama Tigers football program is the intercollegiate American football team for the University of West Alabama located in the U.S. state of Alabama.

 The team competes in the NCAA Division II and are members of the Gulf South Conference.

 West Alabama's first football team was fielded in 1938.

 The team plays its home games at the 7,000 seat Tiger Stadium in Livingston, Alabama.

 The Tigers are coached by Brett Gilliland.
</item 19>

<item 20>
List of Pacific Tigers head football coaches
The Pacific Tigers college football team represented University of the Pacific (CA).

 The Tigers competed in the National Collegiate Athletic Association (NCAA) College Division in the years 1937–1968.

 In 1969, the team moved to National Collegiate Athletic Association (NCAA) Division I and stayed there until disbanding after the 1995 season.
</item 20>
=== END ITEM id=786ba59293ca8bff ===

=== ITEM id=e49f21e4703ed1f1 ===
Gold sentences and facts:
Sentence 0: Cuban War of Independence An estimated 200,000 Cubans died in Spanish concentration camps . Date February 24 , 1895 -- February 15 , 1898 ( 2 years , 11 months , 3 weeks and 1 day ) Location Cuba ( Caribbean ) Result Cuban victory American Intervention ; Expulsion of the Spanish colonial government during Spanish -- American War ( 1898 ) . Treaty of Paris United States Military Government in Cuba Cuban independence Belligerents Spain Spanish Cuba Spanish Philippines Cuban nationalists United States Commanders and leaders Arsenio Linares Manuel Macías Ramón Blanco Valeriano Weyler Patricio Montojo Pascual Cervera Máximo Gómez Calixto García José Martí † Antonio Maceo † Nelson A. Miles William Shafter George Dewey William T. Sampson Strength 196,000 53,774 rebels 28,000 -- 60,000 US regulars and 200,000 + volunteers Casualties and losses 786 killed in action 8,627 DOW 53,313 dead from disease 900 killed in action ( 1898 ) 5,180 Cuban insurgents died in combat 3,437 Cuban insurgents dead from disease 385 US soldiers died in combat 2,061 US soldiers dead from disease 300,000 total Cubans dead ( most of them civilian fatalities in the concentration camps )
  Fact 0.0: An estimated 200,000 Cubans died in Spanish concentration camps.
  Fact 0.1: The Cuban War of Independence started on February 24, 1895.
  Fact 0.2: The Cuban War of Independence ended on February 15, 1898.
  Fact 0.3: The Cuban War of Independence lasted 2 years, 11 months, 3 weeks and 1 day.
  Fact 0.4: The Cuban War of Independence took place in Cuba in the Caribbean.
  Fact 0.5: The result of the Cuban War of Independence was a Cuban victory.
  Fact 0.6: The result of the Cuban War of Independence included American intervention.
  Fact 0.7: The result of the Cuban War of Independence included the expulsion of the Spanish colonial government.
  Fact 0.8: The expulsion of the Spanish colonial government happened during the Spanish-American War (1898).
  Fact 0.9: The Treaty of Paris is listed as a result.
  Fact 0.10: The United States Military Government in Cuba is listed as a result.
  Fact 0.11: Cuban independence is listed as a result.
  Fact 0.12: The belligerents were Spain, Spanish Cuba, Spanish Philippines, Cuban nationalists and the United States.
  Fact 0.13: The commanders and leaders listed include Arsenio Linares, Manuel Macias, Ramon Blanco, Valeriano Weyler, Patricio Montojo and Pascual Cervera.
  Fact 0.14: The commanders and leaders listed include Maximo Gomez, Calixto Garcia, Jose Marti (died) and Antonio Maceo (died).
  Fact 0.15: The commanders and leaders listed include Nelson A. Miles, William Shafter, George Dewey and William T. Sampson.
  Fact 0.16: The strength figures include 196,000 and 53,774 rebels.
  Fact 0.17: The strength figures include 28,000 to 60,000 US regulars.
  Fact 0.18: The strength figures include 200,000 or more volunteers.
  Fact 0.19: 786 were killed in action.
  Fact 0.20: 8,627 died of wounds.
  Fact 0.21: 53,313 died from disease.
  Fact 0.22: 900 were killed in action in 1898.
  Fact 0.23: 5,180 Cuban insurgents died in combat.
  Fact 0.24: 3,437 Cuban insurgents died from disease.
  Fact 0.25: 385 US soldiers died in combat.
  Fact 0.26: 2,061 US soldiers died from disease.
  Fact 0.27: The total of Cubans dead was 300,000.
  Fact 0.28: Most of the 300,000 Cubans dead were civilian fatalities in the concentration camps.
Sentence 1: Martí was killed shortly after landing on May 19 , 1895 , at Dos Rios , but Máximo Gomez and Antonio Maceo fought on , taking the war to all parts of Oriente . By the end of June , all of Camagüey was at war . Based on new research in Cuban sources , historian John Lawrence Tone demonstrated that Gomez and Maceo were the first to force the civilian forces to choose sides . `` Either they relocated to the east side of the islands , where the Cubans controlled the mountainous terrain , or they would be accused of supporting the Spanish and be subject to immediate trial and execution . '' Continuing west , they were joined by 1868 war veterans , such as Polish internationalist General Carlos Roloff and Serafín Sánchez in Las Villas , who brought weapons , men and experience to the revolutionaries ' arsenal .
  Fact 1.0: Jose Marti was killed shortly after landing on May 19, 1895.
  Fact 1.1: Jose Marti was killed at Dos Rios.
  Fact 1.2: Maximo Gomez fought on after Marti was killed.
  Fact 1.3: Antonio Maceo fought on after Marti was killed.
  Fact 1.4: Gomez and Maceo took the war to all parts of Oriente.
  Fact 1.5: By the end of June, all of Camaguey was at war.
  Fact 1.6: Historian John Lawrence Tone demonstrated, based on new research in Cuban sources, that Gomez and Maceo were the first to force the civilian forces to choose sides.
  Fact 1.7: Civilians had to relocate to the east side of the islands, where the Cubans controlled the mountainous terrain, or be accused of supporting the Spanish.
  Fact 1.8: Civilians who were accused of supporting the Spanish would be subject to immediate trial and execution.
  Fact 1.9: Gomez and Maceo continued west.
  Fact 1.10: Gomez and Maceo were joined by 1868 war veterans.
  Fact 1.11: Polish internationalist General Carlos Roloff was one of the 1868 war veterans who joined them.
  Fact 1.12: Serafin Sanchez was one of the 1868 war veterans who joined them in Las Villas.
  Fact 1.13: The 1868 war veterans brought weapons, men and experience to the revolutionaries' arsenal.
Sentence 2: During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class . The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class . The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in 1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida . His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians in both the U.S. and Cuba .
  Fact 2.0: During the years 1869 to 1888, the so-called Rewarding Truce took place.
  Fact 2.1: The Rewarding Truce lasted 17 years.
  Fact 2.2: The Rewarding Truce lasted from the end of the Ten Years' War in 1878.
  Fact 2.3: There were fundamental social changes in Cuban society during the Rewarding Truce.
  Fact 2.4: Slavery was abolished in October 1886.
  Fact 2.5: Freedmen joined the ranks of farmers and the urban working class after the abolition of slavery.
  Fact 2.6: The Cuban economy could no longer sustain itself with the shift and changes.
  Fact 2.7: Many wealthy Cubans lost their property.
  Fact 2.8: Many wealthy Cubans joined the urban middle class.
  Fact 2.9: The number of sugar mills dropped and efficiency increased.
  Fact 2.10: Only companies and the most powerful plantation owners remained in business.
  Fact 2.11: The Central Board of Artisans was formed in 1879.
  Fact 2.12: Many more such groups followed across the island.
  Fact 2.13: Jose Marti was deported to Spain a second time in 1878.
  Fact 2.14: Jose Marti moved to the United States in 1881.
  Fact 2.15: In the United States, Marti mobilized support from the Cuban exile community.
  Fact 2.16: Marti mobilized support especially in Ybor City (Tampa area) and Key West, Florida.
  Fact 2.17: Marti's goal was revolution to achieve independence from Spain.
  Fact 2.18: Marti lobbied against the U.S. annexation of Cuba.
  Fact 2.19: Some politicians in both the U.S. and Cuba desired the U.S. annexation of Cuba.

Retrieved items:
<item 1>
Cuban War of Independence
In mid-September , representatives of the five Liberation Army Corps assembled in Jimaguayú , Camagüey to approve the `` Jimaguayú Constitution . '' They
established a central government , which grouped the executive and legislative powers into one entity named `` Government Council '' , headed by Salvador
Cisneros and Bartolomé Masó . After some time of consolidation in the three eastern provinces , the liberation armies headed for Camagüey and then Matanzas ,
outmaneuvering and deceiving the Spanish Army several times . They defeated Spanish Gen. Arsenio Martínez - Campos y Antón , who had gained victory in the Ten -
Year War , and killed his most trusted general at Peralejo . Campos tried the same strategy he had employed in the Ten Years ' War , constructing a broad belt
across the island , called the trocha , about 80 km long and 200 m wide . This defense line was to confine rebel activities to the eastern provinces . The belt
was developed along a railroad from Jucaro in the south to Morón in the north .
</item 1>

<item 2>
Cuban War of Independence
Contents ( hide ) 1 Background 2 War 3 The Maine incident 4 The Spanish -- American War 5 Peace 6 Analysis 7 See also 8 References 9 Further reading Background
During the years 1869 -- 1888 of the so - called `` Rewarding Truce '' , lasting for 17 years from the end of the Ten Years ' War in 1878 , there were
fundamental social changes in Cuban society . With the abolition of slavery in October 1886 , freedmen joined the ranks of farmers and the urban working class .
The economy could no longer sustain itself with the shift and changes ; therefore , many wealthy Cubans lost their property , and joined the urban middle class
. The number of sugar mills dropped and efficiency increased : only companies , and the most powerful plantation owners , remained in business followed by the
Central Board of Artisans in 1879 , and many more across the island . After his second deportation to Spain in 1878 , José Martí moved to the United States in
1881 . There he mobilized the support of the Cuban exile community , especially in Ybor City ( Tampa area ) and Key West , Florida .
</item 2>

<item 3>
Cuban War of Independence
As the war went on , the major obstacle to Cuban success was weapons supply . Although weapons and funding came from within the Cuban exile community and
supporters in the United States , the supply operation violated American laws . These were enforced by the U.S. Coast Guard : of 71 attempted re-supply missions
, only 27 got through ; 5 were stopped by the Spanish , but 33 were stopped by the U.S. Coast Guard . In 1897 , the liberation army maintained a privileged
position in Camagüey and Oriente , where the Spanish controlled only a few cities . Spanish Liberal leader Práxedes Mateo Sagasta admitted in May 1897 : ``
After having sent 200,000 men and shed so much blood , we do n't own more land on the island than what our soldiers are stepping on '' . The rebel force of
3,000 defeated the Spanish in various encounters , such as the Battle of La Reforma , and forcing the surrender of Las Tunas on August 30 . The Spaniards were
kept on the defensive . Las Tunas had been guarded by over 1,000 well - armed and well - supplied men .
</item 3>

<item 4>
Cuban War of Independence
Blaine 's vision did not allow the existence of an independent Cuba . `` Martí noticed with alarm the movement to annex Hawaii , viewing it as establishing a
pattern for Cuba ... '' War This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( February 2012 ) ( Learn how and when to remove this template message ) On December 25 , 1894 , three ships ; the
Lagonda , the Almadis and the Baracoa , set sail for Cuba from Fernandina Beach , Florida , loaded with soldiers and weapons . Two of the ships were seized by
US authorities in early January , but the proceedings went ahead . Not to be dissuaded , on March 25 , Martí presented the Manifesto of Montecristi , which
outlined the policy for Cuba 's war of independence : The war was to be waged by blacks and whites alike ; Participation of all blacks was crucial for victory ;
Spaniards who did not object to the war effort should be spared , Private rural properties should not be damaged ; and The revolution should bring new economic
life to Cuba .
</item 4>

<item 5>
Cuban War of Independence
As stipulated at the Jimaguayü Assembly two years earlier , a second Constituent Assembly met in La Yaya , Camagüey , on October 10 , 1897 . The newly adopted
constitution provided that military command was to be subordinated to civilian rule . The government was confirmed , naming Bartolomé Masó President and Domingo
Méndez Capote Vice President . Madrid decided to change its policy towards Cuba , and replaced Weyler . It also drew up a colonial constitution for Cuba and
Puerto Rico , and installed a new government in Havana . But with half the country out of its control and the other half in arms , the colonial government was
powerless and these changes were rejected by the rebels . The Maine incident Main article : USS Maine ( ACR - 1 ) Wreckage of the Maine , 1898 The Cuban
struggle for independence had captured the American imagination for years . Some newspapers had agitated for US intervention , especially because of its large
financial investment , and featured sensational stories of Spanish atrocities against the native Cuban population , which were exaggerated for propaganda . Such
coverage continued after Spain had replaced Weyler and changed its policies .
</item 5>

<item 6>
Cuban War of Independence
When Cuba 's first war of independence broke out in 1868 , some of those same soldiers were assigned to Cuba ; they brought along what by then become a
derogatory Spanish slur for insurgents . The Cubans adopted the name with pride . After the Ten Years ' War , the government had forbidden possession of weapons
by private individuals . From the beginning of the uprising , the rebels were hampered by the lack of suitable weapons . They compensated by using guerrilla -
style fighting , based on quick raids and fades to the environment , the element of surprise , mounting their forces on fast horses , and using machetes against
regular troops on the march . They acquired most of their weapons and ammunition in raids on the Spaniards . Between June 11 , 1895 , and November 30 , 1897 ,
out of sixty attempts to bring weapons and supplies to the rebels from outside the country , only one succeeded through the protection of the British . Twenty -
eight ships were intercepted within U.S. territory ; five were intercepted at sea by the U.S.
</item 6>

<item 7>
Cuban War of Independence
His goal was revolution in order to achieve independence from Spain . Martí lobbied against the U.S. annexation of Cuba , which was desired by some politicians
in both the U.S. and Cuba . After deliberations with patriotic clubs across the United States , the Antilles and Latin America , `` El Partido Revolucionario
Cubano '' ( The Cuban Revolutionary Party ) was in a state of pendency and was affected by a growing fear that the U.S. government would try to annex Cuba
before the revolution could liberate the island from Spain '' . A new trend of aggressive U.S. `` influence '' was expressed by Secretary of State James G.
Blaine 's suggestion that all of Central and South America would some day fall to the U.S. : `` That rich island '' , Blaine wrote on 1 December 1881 , `` the
key to the Gulf of Mexico , is , though in the hands of Spain , a part of the American commercial system ... If ever ceasing to be Spanish , Cuba must
necessarily become American and not fall under any other European domination '' . Blaine 's vision did not allow the existence of an independent Cuba .
</item 7>

<item 8>
Cuban War of Independence
Around that time , Spanish forces in Cuba numbered about 80,000 , of which 20,000 were regular troops and 60,000 were Spanish and Cuban volunteer militia . The
latter were a locally enlisted force that took care of most of the `` guard and police '' duties on the island . Wealthy landowners would `` volunteer '' a
number of their slaves to serve in this force , which was under local control as militia and not under official military command . By December , Spain had sent
98,412 regular troops to the island , and the colonial government increased the Volunteer Corps to 63,000 men . By the end of 1897 , there were 240,000 regulars
and 60,000 irregulars on the island . The revolutionaries were far outnumbered . The Mambises were named after the Negro Spanish officer , Juan Ethninius Mamby
who joined the Dominican fight for independence in 1844 . The Spanish soldiers referred to the insurgents in the Dominican Republic as `` the men of Mamby '' or
`` Mambies '' .
</item 8>

<item 9>
Cuban War of Independence
The insurrection began on February 24 , 1895 , with uprisings all across the island . In Oriente , the most important ones took place in Santiago , Guantánamo ,
Jiguaní , San Luis , El Cobre , El Caney , Alto Songo , Bayate , and Baire . The uprisings in the central part of the island , such as Ibarra , Jagüey Grande ,
and Aguada , suffered from poor coordination and failed ; the leaders were captured , some of them deported and some executed . In the province of Havana , the
insurrection was discovered before it was underway , and authorities detained its leaders . The insurgents further west in Pinar del Río were ordered by rebel
leaders to wait . On April 1 and 11 , 1895 , the main Mambi leaders landed on two expeditions in Oriente : Major General Antonio Maceo along with 22 members
near Baracoa , and José Martí , Máximo Gómez and 4 other members in Playitas .
</item 9>

<item 10>
Cuban War of Independence
On December 10 , 1898 , the United States and Spain signed the Treaty of Paris , which recognized Cuban independence . Although the Cubans had participated in
the liberation efforts , the United States prevented Cuba from participating in the Paris peace talks and signing the treaty . The treaty set no time limit for
U.S. occupation and the Isle of Pines was excluded from Cuba . The treaty officially granted Cuba 's independence , but U.S. General William R. Shafter refused
to allow Cuban General Calixto García and his rebel forces to participate in the surrender ceremonies in Santiago de Cuba . Analysis Most Spanish historians
argue that the insurgency could not have succeeded on its own . Cuban historians argue the Cubans were on the verge of winning in 1898 and needed no outside
help . See also José Semidei Rodríguez Juan Ríus Rivera References Jump up ^ `` Liberty , Equality , Power : A History of the American People , Volume II :
Since 1863 , Concise Edition '' ^ Jump up to : Clodfelter ( 2017 ) .
</item 10>
=== END ITEM id=e49f21e4703ed1f1 ===

=== ITEM id=fcde5aa77d3eb6a3 ===
Gold sentences and facts:
Sentence 0: Cars 2 is a 2011 American computer-animated action comedy spy film produced by Pixar Animation Studios for Walt Disney Pictures.
  Fact 0.0: Cars 2 is a film.
  Fact 0.1: Cars 2 was released in 2011.
  Fact 0.2: Cars 2 is American.
  Fact 0.3: Cars 2 is computer-animated.
  Fact 0.4: Cars 2 is an action comedy spy film.
  Fact 0.5: Cars 2 was produced by Pixar Animation Studios.
  Fact 0.6: Cars 2 was produced for Walt Disney Pictures.
Sentence 1: Lin-Manuel Miranda ( ; born January 16, 1980) is an American composer, lyricist, playwright, and actor best known for creating and starring in the Broadway musicals "Hamilton" and "In the Heights".
  Fact 1.0: Lin-Manuel Miranda was born January 16, 1980.
  Fact 1.1: Lin-Manuel Miranda is American.
  Fact 1.2: Lin-Manuel Miranda is a composer, lyricist, playwright, and actor.
  Fact 1.3: Lin-Manuel Miranda is best known for creating and starring in the Broadway musical Hamilton.
  Fact 1.4: Lin-Manuel Miranda is best known for creating and starring in the Broadway musical In the Heights.
Sentence 2:  He co-wrote the songs for Disney's "Moana" soundtrack (2016) and is set to star in their upcoming film "Mary Poppins Returns".
  Fact 2.0: Lin-Manuel Miranda co-wrote the songs for Disney's Moana soundtrack.
  Fact 2.1: The Moana soundtrack is from 2016.
  Fact 2.2: Lin-Manuel Miranda is set to star in Disney's upcoming film Mary Poppins Returns.

Retrieved items:
<item 1>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 1>

<item 2>
The Godfather Part II (soundtrack)
The Godfather Part II is the soundtrack from the movie of the same name, released in 1974 by ABC, and 1991 on compact disc by MCA.

 The original score was composed by Nino Rota and conducted by Carmine Coppola, who also provided source music for the film.

 Rota expands upon two of the three main themes from the first film: "The Godfather Waltz" and "Michael's Theme", while "The Love Theme" from the first film
makes a brief appearance during a flashback sequence ("Remember Vito Andolini").

 There are several new themes, including one for Kay (Diane Keaton), and two for young Vito (Robert De Niro): "The Immigrant Theme" and "The Tarantella",
introduced in "A New Carpet".
</item 2>

<item 3>
Cars 2
Cars 2 is a 2011 American computer-animated action comedy spy film produced by Pixar Animation Studios for Walt Disney Pictures.

 It is the sequel to 2006's "Cars", and features the voices of Owen Wilson, Larry the Cable Guy, Michael Caine, Emily Mortimer, John Turturro, and Eddie Izzard.

 In the film, race car Lightning McQueen and tow truck Mater head to Japan and Europe to compete in the World Grand Prix, but Mater becomes sidetracked with
international espionage.

 The film was directed by John Lasseter, written by Ben Queen, and produced by Denise Ream.
</item 3>

<item 4>
List of Walt Disney Pictures films
This is a list of films released theatrically under the Walt Disney Pictures banner (known as that since 1983, with "Never Cry Wolf" as its first release) and
films released before that under the former name of the parent company, Walt Disney Productions (1929–1983).

 Most films listed here were distributed in the United States by the company's distribution division, Walt Disney Studios Motion Pictures (formerly known as
Buena Vista Distribution Company [1953–1987] and Buena Vista Pictures Distribution [1987–2007]).

 The Disney features produced before "Peter Pan" (1953) were originally distributed by RKO Radio Pictures, and are now distributed by Walt Disney Studios Motion
Pictures.
</item 4>

<item 5>
Toy Story 3
Toy Story 3 is a 2010 American 3D computer-animated comedy-drama film produced by Pixar Animation Studios for Walt Disney Pictures.

 It is the third installment in Pixar's "Toy Story" series, and the sequel to 1999's "Toy Story 2".

 It was directed by Lee Unkrich, the editor of the first two films and the co-director of "Toy Story 2", written by Michael Arndt, while Unkrich wrote the story
along with John Lasseter and Andrew Stanton, respectively director and co-writer of the first two films.

 The plot focuses on the toys Woody, Buzz Lightyear, and their friends dealing with an uncertain future as their owner, Andy, prepares to leave for college.
</item 5>

<item 6>
Cars 2 (video game)
Cars 2 (also known as Cars 2: The Video Game) is a racing game developed by Avalanche Software.

 It is based on the film "Cars 2", the sequel to the 2006 film "Cars".

 Originally announced at E3 2011, the game was released by Disney Interactive on major platforms in North America on June 21, 2011, and in Australia 2 days
later.

 The game was released in Europe on July 22, 2011.

 The PlayStation 3 version of the game was reported to feature stereoscopic 3D gameplay.

 A Nintendo 3DS version was released on November 1, 2011 (the same day the film was released on DVD and Blu-ray).

 A PlayStation Portable version was released in North America on November 8, 2011.

 It was also released in Europe on November 4, 2011.

 It was the last Pixar game to be released for the PlayStation Portable.
</item 6>

<item 7>
Your Obedient Servant (song)
"Your Obedient Servant" is the twentieth song from Act 2 of the musical "Hamilton", based on the life of Alexander Hamilton, which premiered on Broadway in
2015.

 Lin-Manuel Miranda wrote both the music and lyrics to the song.

 The song is sung by the characters of Hamilton and Aaron Burr, originally performed by Miranda and Leslie Odom Jr., respectively.
</item 7>

<item 8>
Hamilton (album)
Hamilton is the cast album to the 2015 musical "Hamilton".

 The musical is based on the 2004 biography of Alexander Hamilton written by Ron Chernow, with music, lyrics, and book by Lin-Manuel Miranda.

 The recording stars Lin-Manuel Miranda, Leslie Odom Jr., Phillipa Soo, Renée Elise Goldsberry, Christopher Jackson, Daveed Diggs, Anthony Ramos, Okieriete
Onaodowan, Jasmine Cephas Jones, and Jonathan Groff.

 It also features Jon Rua, Thayne Jasperson, Sydney James Harcourt, Ariana DeBose, and Sasha Hutchings.

 It achieved the largest first week sales for a digital cast album and is the highest-charting cast album since 1963.

 It was the highest-selling Broadway cast album of 2015 and peaked at number one on the Rap Album chart, the first cast album to ever do so.
</item 8>

<item 9>
Frozen (2013 film)
Frozen is a 2013 American 3D computer-animated musical fantasy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 53rd Disney animated feature film.

 Inspired by Hans Christian Andersen's fairy tale "The Snow Queen", the film tells the story of a fearless princess who sets off on a journey alongside a rugged
iceman, his loyal pet reindeer, and a naïve snowman to find her estranged sister, whose icy powers have inadvertently trapped the kingdom in eternal winter.
</item 9>

<item 10>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 10>

<item 11>
The Polar Bears
The Polar Bears is a 2012 3D computer animated short film presented by The Coca-Cola Company, produced by Ridley Scott, written by David Reynolds, and directed
by John Stevenson.

 The film features the voices of Lin-Manuel Miranda, Armie Hammer, Jonathan Adams, and Megyn Price.

 The film is based on Coca-Cola's iconic polar bears and was released on the company's website and YouTube channel on December 31, 2012.
</item 11>

<item 12>
Muppets Most Wanted (soundtrack)
Muppets Most Wanted: An Original Walt Disney Records Soundtrack is a soundtrack album released by Walt Disney Records on March 18, 2014 for the musical comedy
film "Muppets Most Wanted".

 The soundtrack features six original songs, two re-recordings of popular Muppet songs ("The Muppet Show Theme" and "Together Again"), three cover versions of
existing songs (Allen Toussaint's "Working in the Coal Mine", Maroon 5's "Moves Like Jagger", and Los del Río's "Macarena (Bayside Boys Mix)"), an orchestral
suite by Christophe Beck, five demos by Bret McKenzie, and eight dialogue tracks.
</item 12>

<item 13>
List of songs recorded by Motion City Soundtrack
American rock band Motion City Soundtrack recorded songs for six studio albums, various soundtracks, compilations, and non-album singles.

 The majority of the group's original material was written by vocalist and guitarist Justin Pierre.

 The band also recorded cover versions of other artists' songs at various points throughout their career, including by the Beatles, Limbeck, the Police, R.E.M.,
the Rentals, Rilo Kiley, Trampled by Turtles, and the Weakerthans.

 In all, the group recorded 107 songs, nine of which were covers.
</item 13>

<item 14>
Moana (soundtrack)
Moana: Original Motion Picture Soundtrack is the soundtrack to the 2016 Disney animated film "Moana".

 The soundtrack was released by Walt Disney Records on November 19, 2016.

 It features songs written by Lin-Manuel Miranda, Mark Mancina and Opetaia Foa'i, with lyrics in English, Samoan, Tokelauan, and Tuvalu.

 The two-disc deluxe edition includes the score, which was composed by Mancina, as well as demos, outtakes and instrumental karaoke tracks.
</item 14>

<item 15>
Cabinet Battle
"Cabinet Battle #1", "Cabinet Battle #2", and "Cabinet Battle #3" are songs written for Act II of the musical "Hamilton", based on the life of Alexander
Hamilton, which premiered on Broadway in 2015.

 Lin-Manuel Miranda wrote both the music and lyrics to the song.
</item 15>

<item 16>
Lin-Manuel Miranda
Lin-Manuel Miranda ( ; born January 16, 1980) is an American composer, lyricist, playwright, and actor best known for creating and starring in the Broadway
musicals "Hamilton" and "In the Heights".

 He co-wrote the songs for Disney's "Moana" soundtrack (2016) and is set to star in their upcoming film "Mary Poppins Returns".

 Miranda's awards include a Pulitzer Prize, two Grammy Awards, an Emmy Award, a MacArthur Fellowship, and three Tony Awards.
</item 16>

<item 17>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 17>

<item 18>
Sing (2016 American film)
Sing is a 2016 American 3D computer-animated musical comedy film produced by Illumination Entertainment.

 It was directed and written by Garth Jennings, co-directed by Christophe Lourdelet, and starring the voices of Matthew McConaughey, Reese Witherspoon, Seth
MacFarlane, Scarlett Johansson, John C. Reilly, Taron Egerton, and Tori Kelly.

 The film is about a group of anthropomorphic animals that enter a singing competition, hosted by a koala hoping to save his theater.
</item 18>

<item 19>
Motion City Soundtrack discography
The following is the discography of Motion City Soundtrack, an American rock band that formed in Minneapolis, Minnesota in 1997.

 The band's line-up consisted of vocalist and guitarist Justin Pierre, lead guitarist Joshua Cain, keyboardist Jesse Johnson, bassist Matthew Taylor, and
drummer Tony Thaxton.

 Over the course of their nearly twenty-year career, the group toured heavily and released six studio albums, the majority on independent label Epitaph Records.

 The band's sound, at times described as pop punk or emo, made notable use of the Moog synthesizer.
</item 19>

<item 20>
Return to Never Land
Return to Never Land (also known as Peter Pan 2 or Peter Pan In: Return to Never Land) is a 2002 American animated musical fantasy-adventure film produced by
Walt Disney Television Animation, and released by Walt Disney Pictures and distributed by Walt Disney Studios Motion Pictures.

 The film is a sequel to Walt Disney Feature Animation 1953 film "Peter Pan", It is based on J. M. Barrie's novel "Peter and Wendy", and had a worldwide gross
of $109 million.
</item 20>
=== END ITEM id=fcde5aa77d3eb6a3 ===

=== ITEM id=41c9ddbca9f31503 ===
Gold sentences and facts:
Sentence 0: Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.
  Fact 0.0: Kim Dong-jun's Hangul name is 김동준.
  Fact 0.1: Kim Dong-jun's Hanja name is 金桐俊.
  Fact 0.2: Kim Dong-jun was born February 11, 1992.
  Fact 0.3: Kim Dong-jun is a South Korean singer.
  Fact 0.4: Kim Dong-jun is a South Korean actor.
Sentence 1: Charlie Harper (born David Charles Perez, 25 May 1944, Hackney, London) is a British singer and songwriter.
  Fact 1.0: Charlie Harper was born David Charles Perez.
  Fact 1.1: Charlie Harper was born on 25 May 1944.
  Fact 1.2: Charlie Harper was born in Hackney, London.
  Fact 1.3: Charlie Harper is a British singer.
  Fact 1.4: Charlie Harper is a British songwriter.

Retrieved items:
<item 1>
As One (musical duo)
As One () is a South Korean R&B duo consisting of Korean-American singers Lee Min-young (known as Lee Min) and Chae Da-hee (known as Crystal).

 They are signed to record label Brand New Music.
</item 1>

<item 2>
Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Super Junior-D&E, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 2>

<item 3>
Collins &amp; Harlan
Collins & Harlan, the team of Arthur Collins and Byron G. Harlan formed a popular comic duet between 1903 and 1926.

 They sang ragtime standards as well as what were known as "Coon songs" – music sung by white performers in a black dialect.

 Their material also employed many other stereotypes of the time including Irishmen and farmers.

 Fellow recording artist Billy Murray nicknamed them "The Half-Ton Duo" as both men were rather overweight.

 Collins and Harlan produced many number one hits with recordings of minstrel songs such as "My Gal Irene", "I Know Dat I'll be Happy Til I Die", "Who Do You
Love?"

 and "Down Among the Sugarcane".

 Their song "That Funny Jas Band from Dixieland", recorded November 8, 1916, is among the first recorded uses of the word "jas" which eventually evolved to
"jass", and to the current spelling "jazz".
</item 3>

<item 4>
Gunnar Nelson (musician)
Gunnar Eric Nelson (born September 20, 1967) is an American musician, singer, and songwriter and international multi-platinum recording artist.
</item 4>

<item 5>
List of songs written by Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Donghae & Eunhyuk, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 5>

<item 6>
Charlie Harper (singer)
Charlie Harper (born David Charles Perez, 25 May 1944, Hackney, London) is a British singer and songwriter.

 He is best known as the lead singer from the punk band U.K. Subs.
</item 6>

<item 7>
Karaoke Star Jr.
Karaoke Star Jr. is a reality television show for children that airs on YTV and CMT.

 This show is just like the show Karaoke Star, except it features kids instead of adults.

 It is hosted by Paul McGuire (CMT) and Phil Guerrero (YTV).

 The purpose of the show is to discover Canada's first ever Karaoke Star Jr.

 The show premiered on YTV and CMT on March 16, 2009 at 7pm ET.

 New episodes of the show now air every Monday on these stations.

 Jamiee is the winner from the first season.
</item 7>

<item 8>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 8>

<item 9>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 9>

<item 10>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 10>

<item 11>
Tom Johnston (musician)
Charles Thomas "Tom" Johnston (born August 15, 1948) is an American musician.

 He is a guitarist and vocalist, known principally as a founder, guitarist, lead vocalist and songwriter for the rock group The Doobie Brothers, as well as for
his own solo career.

 His off-and-on career with The Doobie Brothers spans more than 40 years, during which time the band exhibited numerous successful styles.
</item 11>

<item 12>
Afrodiziak
Afrodiziak was a British singing group composed of Caron Wheeler, Claudia Fontaine, and later Naomi Thompson, that was active in the 1980s.

 As a duo, Wheeler and Fontaine were best known for performing backing vocals on The Jam's final single "Beat Surrender" in 1982 (with whom they also performed
on their final tour) and Elvis Costello's 1983 album "Punch the Clock", especially its single, the international hit "Everyday I Write the Book".

 After the addition of a third member, Naomi Thompson, they went on to sing for acts such as Heaven 17 and Howard Jones.

 Afrodiziak performed backing vocals on the hit single Free Nelson Mandela, including the a cappella intro, staging it at The Tube (Channel4) in March 1984.

 Heaven 17's 1984 album, "How Men Are", featured them prominently, especially on the singles "Sunset Now" and "And That's No Lie".
</item 12>

<item 13>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 13>

<item 14>
Kim Dong-jun (footballer)
Kim Dong-jun (Korean: 김동준 , born 19 December 1994) is a South Korean footballer who plays as a goalkeeper for Yonsei University and South Korea national team.
</item 14>

<item 15>
Nangnangnangnang
"Nangnangnangnang" is the eleventh-season premiere of the comedy series "Two and a Half Men" and the first appearance of Amber Tamblyn as Charlie Harper's
estranged daughter, Jenny.

 The episode aired on September 26, 2013.
</item 15>

<item 16>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 16>

<item 17>
Kim Tae-yeon discography
Apart from soundtrack recordings, Taeyeon has also recorded duets with other artists, most notably "Like a Star" with The One and "Different" with Kim Bum-soo,
which peaked at numbers one and two on the Gaon Digital Chart, respectively.
</item 17>

<item 18>
Lonesome Pine Fiddlers
In 1954, Charlie did a session, playing lead guitar, with the Stanley Brothers and also another one on RCA with the Fiddlers, although he was not otherwise
working with them at the time.

 He also worked briefly as a sideman with the Osborne Brothers, although he did not record with them.

 By 1958, Charlie (electric lead guitar) and his wife, Lee (electric bass), had rejoined Ezra and Curly Ray in the Lonesome Pine Fiddlers, who were
experimenting with a more modern sound and working a TV show in Huntington, West Virginia, in addition to daily radio in Pikeville.

 In his later years, Charlie was with the Stanley Brothers.

 Curly Ray also played with the Stanley Brothers at a different time as their fiddler.

 Curly Ray was one of the best fiddlers in Bluegrass.

 This most talented family of musicians were the best, surpassed by none.
</item 18>

<item 19>
Kim Dong-jun
Kim Dong-jun (hangul: 김동준; hanja: 金桐俊; born February 11, 1992) is a South Korean singer and actor.

 He is a member of the South Korean boyband and its sub-group ZE:A Five and ZE:A J.
</item 19>

<item 20>
Can We Talk
The song has also been covered by a Japanese/Korean singer during June 2008.

 The song became the opening theme to the 2012 sitcom "1600 Penn".

 The song was sampled in hip hop duo Luniz's song "Playa Hata" from their debut album "Operation Stackola".

 The song was sung by 19-year-old Victor Sulfa during the semi-finals on season 3 of "New Zealand Idol" as well as Nikko Smith during the Top 10 round on season
4 of "American Idol".

 The song has been featured on at least two different compilation albums including Disc 14 of "Classic Soul Ballads" entitled "Tender Love" and Volume 6 of
MTV's "Party to Go" compilation albums series entitled "MTV Party to Go 6".
</item 20>
=== END ITEM id=41c9ddbca9f31503 ===
