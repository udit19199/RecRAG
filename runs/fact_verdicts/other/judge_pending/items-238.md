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

=== ITEM id=a86a2da955eced89 ===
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
Garajonay National Park, on La Gomera in Spain, covers 40 km², spans six municipalities, and became a national park in 1981 and UNESCO World Heritage Site in
1986. Bulgaria’s Pirin National Park covers 403.56 km², reaches 2,914 m at Vihren, and has been protected since 1962 and UNESCO-listed since 1983. Spain’s
Guadarrama National Park protects nearly 34,000
</item 1>

<item 2>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 2>

<item 3>
Great Smoky Mountains National Park
Great Smoky Mountains National Park is a United States National Park and UNESCO World Heritage Site that straddles the ridgeline of the Great Smoky Mountains,
part of the Blue Ridge Mountains, which are a division of the larger Appalachian Mountain chain.

 The border between Tennessee and North Carolina runs northeast to southwest through the centerline of the park.

 It is the most visited national park in the United States with over 11.3 million recreational visitors in 2016.

 On its route from Maine to Georgia, the Appalachian Trail also passes through the center of the park.

 The park was chartered by the United States Congress in 1934 and officially dedicated by President Franklin Delano Roosevelt in 1940.
</item 3>

<item 4>
Golf La Moraleja
It has 6,000 shareholder members.

 In 2013 it was voted the best golf course in Spain by Deporte & Business and in 2014, La Moraleja 3 was voted the second best golf course in Spain by the
American magazine Golf Digest.

 The Club has hosted competitions such as the World Cup of Golf, the Spanish Open or the Paddle Tennis World Championship.
</item 4>

<item 5>
Guadarrama National Park
Sierra de Guadarrama National Park (in Spanish: "Parque Nacional de la Sierra de Guadarrama") is a national park in Spain, covering nearly 34,000 hectares, the
fifth largest in Spain's national parks system.

 The Guadarrama mountain range ("Sistema Central") contains some ecologically valuable areas, located in the Community of Madrid and Castile and León (provinces
of Segovia and Ávila).

 The law that regulates the recently approved national park was published in the BOE in  26, 2013 (2013--) .
</item 5>

<item 6>
Enagás
Enagás, S.A. (] , originally an initialism for Empresa Nacional del Gas) is a Spanish energy company and European TSO, which owns and operates the nation's gas
grid.

 The firm also owns four liquefied natural gas regasification terminals in the country, at Huelva, Barcelona, Cartagena and Gijon.

 In addition, it owns 50% of the plant BBG (Bilbao) and 100% of Gascan.

 The chairman of Enagás is Antonio Llardén Carratalá and his Chief Executive Officer is Marcelino Oreja Arburúa.

 The firm's headquarters are located in Madrid.

 Apart from Spain, Enagás has presence in Mexico, Perú, Chile, Sweden and in the Trans Adriatic Pipeline (TAP) European project.
</item 6>

<item 7>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 7>

<item 8>
Phawngpui National Park
Phawngpui National Park or Phawngpui Blue Mountain National Park is one of the two national parks of India in Mizoram, the other and the larger being Murlen
National Park.

 It is about 300 km from the main city Aizawl, located in the Lawngtlai district, towards the southeast of Mizoram and relatively close to Burma.

 It bears the name of the mountain Phawngpui, often called the Blue Mountain of Mizoram, which is the highest mountain peak in the state, reaching 2,157 m asl.

 The national park covers the entire mountain along with the surrounding reserve forest.
</item 8>

<item 9>
Badiar National Park
Badiar National Park (French: "Parc National du Badiar" ) is a national park in Guinea, on the border with Senegal and contiguous with Senegal's much larger
Niokolo-Koba National Park.

 It was established on 30 May 1985 (by ordonnance N°124/PRG/85), partly in response to Senegal's concern about poaching in Niokolo-Koba National Park.

 Badiar is an International Union for Conservation of Nature Category II park.
</item 9>

<item 10>
North Cascades National Park
North Cascades National Park is a U.S. National Park located in the state of Washington.

 The park is the largest of the three National Park Service units that comprise the North Cascades National Park Service Complex.

 Several national wilderness areas and British Columbia parkland adjoin the National Park.

 The park features rugged mountain peaks and protects portions of the North Cascades range.
</item 10>

<item 11>
The material surveys international Games, athletes, teams and sports history. Guadalajara’s 2011 Pan American Games hosted 6,000 athletes from 42 nations;
Toronto’s 2015 Games involved 18 communities. At the 2015 Pacific Games, Papua New Guinea led women’s powerlifting, Nauru men’s, Tuvalu won its first gold, and
Nicolas N’Godrela claimed three tennis golds. Other highlights include Iona’s MAAC success, NHL
</item 11>

<item 12>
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
</item 12>

<item 13>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 13>

<item 14>
Hermigua, on northeastern La Gomera, lies 12 km from the island capital; Garajonay National Park covers its south. Tenerife, the Canaries’ largest and most
populous island, contains Teide National Park and the emblematic Roque Cinchado. Guanche mummies preserve pre-Spanish indigenous remains; a Guanche pagan
organization was founded in La Laguna in 2001. Chile’s Cay is an apparently inactive stratovolcano; Penco
</item 14>

<item 15>
Pirin National Park
Pirin National Park (Bulgarian: Национален парк "Пирин" ) is a national park that encompasses the larger part of the Pirin Mountains in south-west Bulgaria,
spanning an area of 403.56 km2 .

 It is one of the three national parks in the country, the others being Rila National Park and Central Balkan National Park.

 The park was established in 1962 and its territory was expanded several times since then.

 Pirin National Park was declared a UNESCO World Heritage Site in 1983.

 The altitude varies from 950 m to 2,914 m at Vihren, Bulgaria's second highest summit and the Balkans' third.
</item 15>

<item 16>
2011 Pan American Games
The 2011 Pan American Games, officially the XVI Pan American Games, was an international multi-sport event that was held from October 14–30, 2011, in
Guadalajara, Jalisco, Mexico.

 Some events were held in the nearby cities of Ciudad Guzmán, Puerto Vallarta, Lagos de Moreno and Tapalpa.

 It was the largest multi-sport event of 2011, with approximately 6,000 athletes from 42 nations participating in 36 sports.

 Both the Pan American and Parapan American Games were organized by the Guadalajara 2011 Organizing Committee (COPAG).

 The 2011 Pan American Games were the third Pan American Games hosted by Mexico (the first country to do so) and the first held in the state of Jalisco.

 Previously, Mexico hosted the 1955 Pan American Games and the 1975 Pan American Games, both in Mexico City.

 The 2011 Parapan American Games were held 20 days after the Pan American Games have ended.
</item 16>

<item 17>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 17>

<item 18>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 18>

<item 19>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska.

 It is the northernmost national park in the U.S. (the entirety of the park lies north of the Arctic Circle) and the second largest at 8,472,506 acres ,
slightly larger in area than Belgium.

 The park consists primarily of portions of the Brooks Range of mountains.

 It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park and preserve two years later in 1980 upon passage of
the Alaska National Interest Lands Conservation Act.

 A large part of the park is protected in the Gates of the Arctic Wilderness which covers 7,167,192 acre .

 The wilderness area adjoins the Noatak Wilderness Area and together they form the largest contiguous wilderness in the United States.
</item 19>

<item 20>
Landes de Gascogne Regional Natural Park
Landes de Gascogne Regional Natural Park (French: "Parc naturel régional des Landes de Gascogne") is a protected area of pine forest, wetland and oceanic
coastline located in the Aquitaine region of southwestern France.
</item 20>
=== END ITEM id=a86a2da955eced89 ===

=== ITEM id=5b0435c3cdd24f68 ===
Gold sentences and facts:
Sentence 0: Sports - related costs for the Summer Games since 1960 is on average USD 5.2 billion and for the Winter Games USD 3.1 billion dollars . Severe cost overruns made the 2014 Winter Olympics the most expensive Olympics in history ; with Russian politician Boris Nemtsov citing allegations of corruption among government officials , and Allison Stewart of the Saïd Business School at Oxford citing tight relationships between the government and construction firms . While originally budgeted at US $12 billion , the budget expanded to US $51 billion , surpassing the estimated $44 billion cost of the 2008 Summer Olympics in Beijing , making Sochi the most expensive Olympics in history .
  Fact 0.0: Sports-related costs for the Summer Games since 1960 are on average USD 5.2 billion.
  Fact 0.1: Sports-related costs for the Winter Games are on average USD 3.1 billion.
Sentence 1: Host City Year Final Operating Budget Total Costs Taxpayer Contribution Profit / Loss Year Debt Paid Off Notes Athens Summer Olympics 1896 3,740,000 ₯ Donations by George Averoff of 1,000,000 ₯ covered potential losses London Summer Olympics 1908 US $394,000 est . £ 6,377 Chamonix Winter Olympics 1924 3,500,000 ₣ 2,000,000 ₣ Paris Summer Olympics 1924 5,496,610 ₣ Amsterdam Summer Olympics 1928 $1,183,000 $18,000 St. Moritz Winter Olympics 1928 CHF 706,000 CHF104 , 800 Los Angeles Summer Olympics 1932 $1,000,000 Berlin Summer Olympics 1936 $30,000,000 London Summer Olympics 1948 £ 761,688 £ 29,000 Helsinki Summer Olympics 1952 1,580,000,000 mk 49,000,000 mk Melbourne Summer Olympics 1956 A £ 5,400,000 A £ 300,000 Tokyo Summer Olympics 1964 US $ 72,000,000 Mexico City Summer Olympics 1968 US $ 176,000,000 Munich Summer Olympics 1972 1,972,000,000 DM Montreal Summer Olympics 1976 CDN $ 207,000,000 CDN $ 1,410,000,000 CDN $ 990,000,000 2006 A special tobacco tax was introduced in May 1976 to fund the loss Lake Placid Winter Olympics 1980 US $ 49,000,000 US $ 169,000,000 Moscow Summer Olympics 1980 US $ 231,000,000 US $ 1,350,000,000 USD $1,190,000,000 deficit This was the year that The United States and 64 other Nations boycotted due to the Soviet invasion of Afghanistan . Sarajevo Winter Olympics 1984 US $ 55,400,000 US $ 110,900,000 US $10,000,000 The first Olympics since 1948 to make a profit Los Angeles Summer Olympics 1984 US $ 320,000,000 US $ 413,000,000 $75,000,000 US $250,000,000 1984 The first Summer Olympics since 1932 to make a profit Calgary Winter Olympics 1988 CDN $ 438,000,000 CDN $ 899,000,000 CDN $ 425,000,000 CDN $ 32,000,000 1988 Seoul Summer Olympics 1988 USD $4,000,000,000 US $300,000,000 1988 A record profit for a government - run Olympiad Barcelona Summer Olympics 1992 US $ 850,000,000 US $ 9,300,000,000 US $10,000,000 1992 Operating costs were put at 9.1 % of the total cost . The vast majority of spending was to improve infrastructure . Albertville Winter Olympics 1992 USD $1,200,000,000 on infrastructure USD $67,000,000 Lillehammer Winter Olympics US $ 1,100,000,000 US $ 250,000,000 Atlanta Summer Olympics US $ 1,800,000,000 US $ 609,000,000 US $ 19,000,000 Despite the profit , Atlanta 's heavy reliance on corporate sponsorship drew criticism of commercialization Nagano Winter Olympics 1998 ~ US $ 10,000,000,000 in new infrastructure Net loss Estimated 2015 The full cost of the Nagano Olympics is unknown , due to Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordering accounting documents burned Sydney Summer Olympics 2000 A $ 6,600,000,000 A $ 3,000,000,000 ( A $ 363 , 5000 , 000 borne by the public ) A $ 2,050,000,000 USD $2,100,000,000 loss 2000 Salt Lake City Winter Olympics 2002 US $ 2,000,000,000 US $ 1,200,000,000 US $ 600,000,000 US $ 101,000,000 2002 Additional security costs were incurred in the wake of the September 11 attacks Athens Summer Olympics US $ 15,000,000,000 US $ 9,000,000,000 US $ 6,200,000,000 US $ 14,500,000,000 The cost of the 2004 Athens Summer Games has been cited as a contributor to the Greek government - debt crisis . Many of the venues lie vacant and rotting ; the Independent newspaper reports as many as 21 out of 22 are unused . Turin Winter Olympics 2006 US $ 700,000,000 USD $3,200,000 The Italian government created a lottery game to cover its financial losses . Beijing Summer Olympics 2008 US $ 44,000,000,000 CNY 1,000,000,000 ( US $ 146,000,000 ) 2008 Vancouver Winter Olympics CDN $ 1,700,000,000 ( US $ 1,260,000,000 ) US $ 6,400,000,000 US $ 2,300,000,000 CDN $ 1,900,000 Included in the total US $ 6,400,000,000 cost are the $1,000,000,000 for security , $2,500,000,000 for transportation extensions and upgrades , and $900,000,000 for the new Vancouver Convention Centre ( An additional $554,000,000 was spent by the city including a portion on the Olympic Village ) . London Summer Olympics 2012 US $ 10,400,000,000 US $ 14,600,000,000 US $ 4,400,000,000 GBP £ nil 2012 Additional costs include $90 million for converting the Olympic Stadium ( London ) to a football venue Sochi Winter Olympics 2014 US $ 51,000,000,000 US $ 53,150,000 The most expensive Olympic Games in history , surpassing the previous record set by the 2008 Beijing Summer Olympic Games . Rio de Janeiro Summer Olympics 2016 US $ 13,100,000,000 US $ 11.6 billion Pyeongchang Winter Olympics 2018 US $ 12,900,000,000 Tokyo Summer Olympics 2020 Beijing Winter Olympics 2022 Paris Summer Olympics 2024 TBA 2026 Winter Olympics 2026 Los Angeles Summer Olympics 2028 TBA 2032
  Fact 1.0: The Athens Summer Olympics of 1896 had a final figure of 3,740,000 ₯.
  Fact 1.1: Donations by George Averoff of 1,000,000 ₯ covered potential losses at the Athens Summer Olympics of 1896.
  Fact 1.2: The London Summer Olympics of 1908 had an estimated figure of US $394,000.
  Fact 1.3: The London Summer Olympics of 1908 had a figure of £ 6,377.
  Fact 1.4: The Chamonix Winter Olympics of 1924 had a figure of 3,500,000 ₣.
  Fact 1.5: The Chamonix Winter Olympics of 1924 had a figure of 2,000,000 ₣.
  Fact 1.6: The Paris Summer Olympics of 1924 had a figure of 5,496,610 ₣.
  Fact 1.7: The Amsterdam Summer Olympics of 1928 had figures of $1,183,000 and $18,000.
  Fact 1.8: The St. Moritz Winter Olympics of 1928 had figures of CHF 706,000 and CHF 104,800.
  Fact 1.9: The Los Angeles Summer Olympics of 1932 had a figure of $1,000,000.
  Fact 1.10: The Berlin Summer Olympics of 1936 had a figure of $30,000,000.
  Fact 1.11: The London Summer Olympics of 1948 had figures of £ 761,688 and £ 29,000.
  Fact 1.12: The Helsinki Summer Olympics of 1952 had figures of 1,580,000,000 mk and 49,000,000 mk.
  Fact 1.13: The Melbourne Summer Olympics of 1956 had figures of A £ 5,400,000 and A £ 300,000.
  Fact 1.14: The Tokyo Summer Olympics of 1964 had a figure of US $ 72,000,000.
  Fact 1.15: The Mexico City Summer Olympics of 1968 had a figure of US $ 176,000,000.
  Fact 1.16: The Munich Summer Olympics of 1972 had a figure of 1,972,000,000 DM.
  Fact 1.17: The Montreal Summer Olympics of 1976 had figures of CDN $ 207,000,000, CDN $ 1,410,000,000 and CDN $ 990,000,000.
  Fact 1.18: The Montreal Summer Olympics had its debt paid off in 2006.
  Fact 1.19: A special tobacco tax was introduced in May 1976 to fund the Montreal Olympics loss.
  Fact 1.20: The Lake Placid Winter Olympics of 1980 had figures of US $ 49,000,000 and US $ 169,000,000.
  Fact 1.21: The Moscow Summer Olympics of 1980 had figures of US $ 231,000,000 and US $ 1,350,000,000.
  Fact 1.22: The Moscow Summer Olympics of 1980 had a USD $1,190,000,000 deficit.
  Fact 1.23: The year 1980 was the year the United States and 64 other nations boycotted the Moscow Olympics due to the Soviet invasion of Afghanistan.
  Fact 1.24: The Sarajevo Winter Olympics of 1984 had figures of US $ 55,400,000, US $ 110,900,000 and US $10,000,000.
  Fact 1.25: The Sarajevo Winter Olympics of 1984 was the first Olympics since 1948 to make a profit.
  Fact 1.26: The Los Angeles Summer Olympics of 1984 had figures of US $ 320,000,000, US $ 413,000,000, $75,000,000 and US $250,000,000.
  Fact 1.27: The Los Angeles Summer Olympics of 1984 was the first Summer Olympics since 1932 to make a profit.
  Fact 1.28: The Calgary Winter Olympics of 1988 had figures of CDN $ 438,000,000, CDN $ 899,000,000, CDN $ 425,000,000 and CDN $ 32,000,000.
  Fact 1.29: The Calgary Winter Olympics had its debt paid off in 1988.
  Fact 1.30: The Seoul Summer Olympics of 1988 had figures of USD $4,000,000,000 and US $300,000,000.
  Fact 1.31: The Seoul Summer Olympics of 1988 was a record profit for a government-run Olympiad.
  Fact 1.32: The Barcelona Summer Olympics of 1992 had figures of US $ 850,000,000, US $ 9,300,000,000 and US $10,000,000.
  Fact 1.33: The Barcelona Summer Olympics had its debt paid off in 1992.
  Fact 1.34: Operating costs at the Barcelona Summer Olympics were 9.1 % of the total cost.
  Fact 1.35: The vast majority of Barcelona Summer Olympics spending was to improve infrastructure.
  Fact 1.36: The Albertville Winter Olympics of 1992 had a figure of USD $1,200,000,000 on infrastructure.
  Fact 1.37: The Albertville Winter Olympics of 1992 had a figure of USD $67,000,000.
  Fact 1.38: The Lillehammer Winter Olympics had figures of US $ 1,100,000,000 and US $ 250,000,000.
  Fact 1.39: The Atlanta Summer Olympics had figures of US $ 1,800,000,000, US $ 609,000,000 and US $ 19,000,000.
  Fact 1.40: Despite the profit, Atlanta's heavy reliance on corporate sponsorship drew criticism of commercialization.
  Fact 1.41: The Nagano Winter Olympics of 1998 had about US $ 10,000,000,000 spent on new infrastructure.
  Fact 1.42: The Nagano Winter Olympics had a net loss, with its debt paid off estimated for 2015.
  Fact 1.43: The full cost of the Nagano Olympics is unknown.
  Fact 1.44: The full cost of the Nagano Olympics is unknown because Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordered accounting documents burned.
  Fact 1.45: The Sydney Summer Olympics of 2000 had figures of A $ 6,600,000,000, A $ 3,000,000,000, A $ 363,5000,000 borne by the public, and A $ 2,050,000,000.
  Fact 1.46: The Sydney Summer Olympics of 2000 had a USD $2,100,000,000 loss.
  Fact 1.47: The Sydney Summer Olympics had its debt paid off in 2000.
  Fact 1.48: The Salt Lake City Winter Olympics of 2002 had figures of US $ 2,000,000,000, US $ 1,200,000,000, US $ 600,000,000 and US $ 101,000,000.
  Fact 1.49: The Salt Lake City Winter Olympics had its debt paid off in 2002.
  Fact 1.50: Additional security costs were incurred for the Salt Lake City Winter Olympics in the wake of the September 11 attacks.
  Fact 1.51: The Athens Summer Olympics of 2004 had figures of US $ 15,000,000,000, US $ 9,000,000,000, US $ 6,200,000,000 and US $ 14,500,000,000.
  Fact 1.52: The cost of the 2004 Athens Summer Games has been cited as a contributor to the Greek government debt crisis.
  Fact 1.53: Many of the Athens 2004 venues lie vacant and rotting.
  Fact 1.54: The Independent newspaper reports as many as 21 out of 22 Athens 2004 venues are unused.
  Fact 1.55: The Turin Winter Olympics of 2006 had figures of US $ 700,000,000 and USD $3,200,000.
  Fact 1.56: The Italian government created a lottery game to cover its financial losses from the Turin Winter Olympics.
  Fact 1.57: The Beijing Summer Olympics of 2008 had figures of US $ 44,000,000,000 and CNY 1,000,000,000 (US $ 146,000,000).
  Fact 1.58: The Beijing Summer Olympics had its debt paid off in 2008.
  Fact 1.59: The Vancouver Winter Olympics had figures of CDN $ 1,700,000,000 (US $ 1,260,000,000), US $ 6,400,000,000 and US $ 2,300,000,000.
  Fact 1.60: The Vancouver Winter Olympics row includes the figure CDN $ 1,900,000.
  Fact 1.61: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $1,000,000,000 for security.
  Fact 1.62: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $2,500,000,000 for transportation extensions and upgrades.
  Fact 1.63: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $900,000,000 for the new Vancouver Convention Centre.
  Fact 1.64: An additional $554,000,000 was spent by the city of Vancouver, including a portion on the Olympic Village.
  Fact 1.65: The London Summer Olympics of 2012 had figures of US $ 10,400,000,000, US $ 14,600,000,000 and US $ 4,400,000,000.
  Fact 1.66: The London Summer Olympics of 2012 had GBP £ nil listed.
  Fact 1.67: Additional costs of the London 2012 Olympics include $90 million for converting the Olympic Stadium (London) to a football venue.
  Fact 1.68: The Sochi Winter Olympics of 2014 had figures of US $ 51,000,000,000 and US $ 53,150,000.
  Fact 1.69: The Sochi Winter Olympics of 2014 were the most expensive Olympic Games in history.
  Fact 1.70: The Sochi Winter Olympics of 2014 surpassed the previous record set by the 2008 Beijing Summer Olympic Games.
  Fact 1.71: The Rio de Janeiro Summer Olympics of 2016 had figures of US $ 13,100,000,000 and US $ 11.6 billion.
  Fact 1.72: The Pyeongchang Winter Olympics of 2018 had a figure of US $ 12,900,000,000.
  Fact 1.73: The table lists the Tokyo Summer Olympics of 2020, the Beijing Winter Olympics of 2022, the Paris Summer Olympics of 2024 and the 2026 Winter Olympics.
  Fact 1.74: The table contains TBA entries alongside the 2020 to 2032 Games.
  Fact 1.75: The table lists the Los Angeles Summer Olympics of 2028 and the 2032 Olympics.

Retrieved items:
<item 1>
Cost of the Olympic Games
July 9 , 2010 . Retrieved February 4 , 2013 . ^ Jump up to : `` Vancouver 's Olympic Games overstated legacy and ignored true costs - 2014 - 02 - 07 - Rabble
Canada '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` IOC HEAD ROGGE HAPPY THAT 2010 VANCOUVER GAMES ARE ON TRACK - 2014 - 02 - 12 - TSN.ca '' . Retrieved 2014 -
02 - 12 . Jump up ^ `` VANCOUVER 2010 TAKES ITS FINAL BOW WITH POSITIVE FINANCIAL FIGURES '' . Retrieved 20 June 2017 . Jump up ^ `` Winner 's curse ? The
economics of hosting the Olympic Games '' . CBC News . July 30 , 2012 . Retrieved February 14 , 2013 . Jump up ^ `` Olympics cost B.C. $925 M '' . CBC News .
July 9 , 2010 . Retrieved February 14 , 2013 .
</item 1>

<item 2>
Cost of the Olympic Games
17 , 2014 , Jump up ^ http://qz.com/753250/rio-2016-is-hosting-the-olympics-ever-worth-it/ Jump up ^
http://olympics.nbcsports.com/2017/06/14/rio-olympics-cost-13-billion/ Jump up ^ `` Finance '' . 2016 Working Group Report ( PDF ) . International Olympic
Committee . March 14 , 2008 . p. 88 . Retrieved March 2 , 2010 . Jump up ^ `` Finance '' ( PDF ) . Rio de Janeiro 2016 Candidate File ( PDF ) . 1 . Brazilian
Olympic Committee . February 16 , 2009 . Archived from the original ( PDF ) on March 20 , 2009 . Retrieved March 2 , 2010 . Jump up ^ Settimi , Christina . ``
By The Numbers : The 2018 Pyeongchang Winter Olympics '' . Forbes . Retrieved 2018 - 03 - 04 .
</item 2>

<item 3>
Cost of the Olympic Games
Jump up ^ `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 . Jump up ^ `` Turin Winter Olympics 2006 - 2014 - 02 -
06 - CIPRA : Living in the Alps '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 -
02 - 07 . Jump up ^ `` Beijing Olympics to cost China 44,000,000,000 dollars - 2008 - 06 - 08 - Pravda News '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` Beijing
Olympics ' profit exceeds 1b yuan '' . Jump up ^ `` Olympics cost B.C. $925 M '' . CBC Sports . July 9 , 2010 . Retrieved February 4 , 2013 .
</item 3>

<item 4>
Cost of the Olympic Games
Cost of the Olympic Games - wikipedia Cost of the Olympic Games Jump to : navigation , search This article possibly contains original research . Please improve
it by verifying the claims made and adding inline citations . Statements consisting only of original research should be removed . ( February 2018 ) ( Learn how
and when to remove this template message ) Sports - related costs for the Summer Games since 1960 is on average USD 5.2 billion and for the Winter Games USD 3.1
billion dollars . Severe cost overruns made the 2014 Winter Olympics the most expensive Olympics in history ; with Russian politician Boris Nemtsov citing
allegations of corruption among government officials , and Allison Stewart of the Saïd Business School at Oxford citing tight relationships between the
government and construction firms . While originally budgeted at US $12 billion , the budget expanded to US $51 billion , surpassing the estimated $44 billion
cost of the 2008 Summer Olympics in Beijing , making Sochi the most expensive Olympics in history . The table below is listing the not so hard costs of the
Games .
</item 4>

<item 5>
Cost of the Olympic Games
000,000,000 US $ 1,200,000,000 US $ 600,000,000 US $ 101,000,000 2002 Additional security costs were incurred in the wake of the September 11 attacks Athens
Summer Olympics US $ 15,000,000,000 US $ 9,000,000,000 US $ 6,200,000,000 US $ 14,500,000,000 The cost of the 2004 Athens Summer Games has been cited as a
contributor to the Greek government - debt crisis . Many of the venues lie vacant and rotting ; the Independent newspaper reports as many as 21 out of 22 are
unused . Turin Winter Olympics 2006 US $ 700,000,000 USD $3,200,000 The Italian government created a lottery game to cover its financial losses .
</item 5>

<item 6>
Cost of the Olympic Games
July 9 , 2010 . Retrieved February 14 , 2013 . Jump up ^ `` London 2012 - Final cost of London 2012 Games revealed '' . Yahoo . October 23 , 2012 . Retrieved
April 3 , 2013 . Jump up ^ Gibson , Owen ( October 24 , 2012 ) . `` Olympic Games 2012 olympics olys , Paralympics 2012 , Olympic legacy , Olympic Stadium ,
London ( News ) , UK news , Politics , Sport '' . The Guardian . London . Jump up ^ `` London Olympics exceed initial budget by £ 6.52 bn '' . Newstatesman.com
. Retrieved 2014 - 02 - 07 . Jump up ^ `` Locog London Organising Committee of the Olympic and Paralympic Games , Olympic Games 2012 olympics olys , British
Olympic Association , Sport politics , Sport '' ( PDF ) . LOCOG FINAL ANNUAL REPORT Page 33 . London . March 31 , 2012 .
</item 6>

<item 7>
Cost of the Olympic Games
London . March 31 , 2012 . The results for the period show a net profit ( ... ) which matches brought forward losses therefore bringing the cumulative financial
position of the Company to £ nil . Jump up ^ Bond , David ( 2012 - 03 - 22 ) . `` BBC Sport - West Ham get Olympic Stadium after government ups funding '' .
Bbc.co.uk . Retrieved 2014 - 02 - 07 . Jump up ^ `` Sochi 2014 : the costliest Olympics yet but where has all the money gone ? '' . The Guardian . Retrieved
2014 - 02 - 12 . Jump up ^ Downie , Andrew . `` Sochi Winter Games made $53 million profit '' , Reuters , Rio De Janeiro , 27 February 2015 . Retrieved on 28
August 2017 . Jump up ^ Why Sochi Is By Far The Most Expensive Olympics Ever ADAM TAYLOR , JAN.
</item 7>

<item 8>
Cost of the Olympic Games
Albertville Winter Olympics 1992 USD $1,200,000,000 on infrastructure USD $67,000,000 Lillehammer Winter Olympics US $ 1,100,000,000 US $ 250,000,000 Atlanta
Summer Olympics US $ 1,800,000,000 US $ 609,000,000 US $ 19,000,000 Despite the profit , Atlanta 's heavy reliance on corporate sponsorship drew criticism of
commercialization Nagano Winter Olympics 1998 ~ US $ 10,000,000,000 in new infrastructure Net loss Estimated 2015 The full cost of the Nagano Olympics is
unknown , due to Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordering accounting documents burned Sydney Summer Olympics 2000 A $
6,600,000,000 A $ 3,000,000,000 ( A $ 363 , 5000 , 000 borne by the public ) A $ 2,050,000,000 USD $2,100,000,000 loss 2000 Salt Lake City Winter Olympics 2002
US $ 2,000,000,000 US $ 1,200,000,
</item 8>

<item 9>
Cost of the Olympic Games
Beijing Summer Olympics 2008 US $ 44,000,000,000 CNY 1,000,000,000 ( US $ 146,000,000 ) 2008 Vancouver Winter Olympics CDN $ 1,700,000,000 ( US $ 1,260,000,000
) US $ 6,400,000,000 US $ 2,300,000,000 CDN $ 1,900,000 Included in the total US $ 6,400,000,000 cost are the $1,000,000,000 for security , $2,500,000,000 for
transportation extensions and upgrades , and $900,000,000 for the new Vancouver Convention Centre ( An additional $554,000,000 was spent by the city including a
portion on the Olympic Village ) .
</item 9>

<item 10>
Cost of the Olympic Games
Sarajevo Winter Olympics 1984 US $ 55,400,000 US $ 110,900,000 US $10,000,000 The first Olympics since 1948 to make a profit Los Angeles Summer Olympics 1984 US
$ 320,000,000 US $ 413,000,000 $75,000,000 US $250,000,000 1984 The first Summer Olympics since 1932 to make a profit Calgary Winter Olympics 1988 CDN $
438,000,000 CDN $ 899,000,000 CDN $ 425,000,000 CDN $ 32,000,000 1988 Seoul Summer Olympics 1988 USD $4,000,000,000 US $300,000,000 1988 A record profit for a
government - run Olympiad Barcelona Summer Olympics 1992 US $ 850,000,000 US $ 9,300,000,000 US $10,000,000 1992 Operating costs were put at 9.1 % of the total
cost . The vast majority of spending was to improve infrastructure . Albertville Winter Olympics 1992 USD $1,200,000,
</item 10>

<item 11>
Cost of the Olympic Games
Retrieved 2014 - 02 - 07 . ^ Jump up to : Nina Berglund . `` Lillehammer marks OL anniversary '' . News In English . Retrieved February 7 , 2014 . compared to
the NOK 8,500,000,000 spent on Lillehammer ^ Jump up to : `` Exchange rate , US dollar ( USD ) '' . Norges Bank . Retrieved February 7 , 2014 . January 1994
7.5109 ^ Jump up to : Schlotterbeck , Bianca ( 19 January 2012 ) . `` Nagano , Japan ( Winter 1998 ) '' . Olympic Cities : Booms and Busts . CNBC . Retrieved 13
February 2013 . Jump up ^ Craig , David ( 2009 ) . Squandered . Constable & Robinson Limited . p. 300 . ISBN 9781849011617 . Jump up ^ `` Olympic glory at any
price ? - John Madden & James Giesecke - 26 Jul 2012 , Business Spectator '' .
</item 11>

<item 12>
Cost of the Olympic Games
000,000 US $ 1,350,000,000 USD $1,190,000,000 deficit This was the year that The United States and 64 other Nations boycotted due to the Soviet invasion of
Afghanistan .
</item 12>

<item 13>
Cost of the Olympic Games
Forbes . Retrieved 2018 - 03 - 04 . External links ( edit ) What did Olympics bring Sydney Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_the_Olympic_Games&oldid=836147866 '' Categories : History of the Olympics History of finance Hidden
categories : Articles that may contain original research from February 2018 All articles that may contain original research All articles with unsourced
statements Articles with unsourced statements from January 2015 Articles with unsourced statements from February 2013 Talk Contents About Wikipedia Монгол Edit
links This page was last edited on 12 April 2018 , at 23 : 15 . About Wikipedia
</item 13>

<item 14>
Cost of the Olympic Games
Retrieved 2014 - 02 - 12 . Jump up ^ `` Sydney 2000 - Auditor Slams Costs '' . Archived from the original on 2005 - 02 - 07 . Jump up ^ `` Hosting the Olympics
: cash cow or money pit ? '' . Retrieved 2012 - 12 - 17 . Jump up ^ Roberts , Selena ( 2002 - 02 - 04 ) . `` IOC 's Rogge Steps into the Cold - Feb 4 , 2002 -
The New York Times '' . Retrieved 2010 - 02 - 13 . Jump up ^ `` Olympics budget nearly $2,000,000,000 - Dec 11 , 2001 - Sports Illustrated '' . CNN . 2001 - 12
- 11 . Retrieved 2014 - 02 - 12 . Jump up ^ `` Mitt Romney 's Olympic history in the spotlight '' . The Daily Telegraph ( Sydney ) . 28 July 2012 . Jump up ^ ``
Salt Lake Tops Forecast - 2002 - 09 - 18 - The New York Times '' .
</item 14>

<item 15>
Cost of the Olympic Games
London Summer Olympics 2012 US $ 10,400,000,000 US $ 14,600,000,000 US $ 4,400,000,000 GBP £ nil 2012 Additional costs include $90 million for converting the
Olympic Stadium ( London ) to a football venue Sochi Winter Olympics 2014 US $ 51,000,000,000 US $ 53,150,000 The most expensive Olympic Games in history ,
surpassing the previous record set by the 2008 Beijing Summer Olympic Games . Rio de Janeiro Summer Olympics 2016 US $ 13,100,000,000 US $ 11.6 billion
Pyeongchang Winter Olympics 2018 US $ 12,900,000,000 Tokyo Summer Olympics 2020 Beijing Winter Olympics 2022 Paris Summer Olympics 2024 TBA 2026 Winter Olympics
2026 Los Angeles Summer Olympics 2028 TBA 2032 See also ( edit ) List of megaprojects References ( edit ) Jump up ^ Bennetts , Marc ( 19 January 2014 ) .
</item 15>

<item 16>
Cost of the Olympic Games
Moritz Winter Olympics 1928 CHF 706,000 CHF104 , 800 Los Angeles Summer Olympics 1932 $1,000,000 Berlin Summer Olympics 1936 $30,000,000 London Summer Olympics
1948 £ 761,688 £ 29,000 Helsinki Summer Olympics 1952 1,580,000,000 mk 49,000,000 mk Melbourne Summer Olympics 1956 A £ 5,400,000 A £ 300,000 Tokyo Summer
Olympics 1964 US $ 72,000,000 Mexico City Summer Olympics 1968 US $ 176,000,000 Munich Summer Olympics 1972 1,972,000,000 DM Montreal Summer Olympics 1976 CDN $
207,000,000 CDN $ 1,410,000,000 CDN $ 990,000,000 2006 A special tobacco tax was introduced in May 1976 to fund the loss Lake Placid Winter Olympics 1980 US $
49,000,000 US $ 169,000,000 Moscow Summer Olympics 1980 US $ 231,000,000 US $ 1,350,000,000 USD $1,
</item 16>

<item 17>
Cost of the Olympic Games
Retrieved 2014 - 02 - 07 . ^ Jump up to : `` Beijing Olympiad : Profit or Loss ? '' . China Internet Information Center . Retrieved 2008 - 08 - 17 . ^ Jump up
to : `` XV Olympic Winter Games : Official Report '' ( PDF ) . International Olympic Committee . 1988 . Retrieved 2014 - 02 - 13 . Jump up ^ Flyvbjerg , Bent ;
Allison Stewart ( 2012 ) . `` Olympic Proportions : Cost and Cost Overrun at the Olympics 1960 - 2012 '' . Working Paper . Saïd Business School , University of
Oxford . Jump up ^ Brunet , Ferran ( 1995 ) . An economic analysis of the Barcelona'92 Olympic Games : resources , financing and impacts `` . Working Paper .
Universitat Autònoma de Barcelona ^ Jump up to : `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 .
</item 17>

<item 18>
Cost of the Olympic Games
International Olympic Committee . Retrieved 2014 - 02 - 13 . ^ Jump up to : `` Official Report of the XXII Olympiad Moscow 1980 '' ( PDF ) . International
Olympic Committee . 1981 . Retrieved 2014 - 02 - 13 . ^ Jump up to : `` FINAL REPORT published by the Organising Committee of the XlVth Winter Olympic Games
1984 at Sarajevo '' ( PDF ) . ^ Jump up to : `` Official Report of the Games of the XXIIIrd Olympiad Los Angeles , 1984 '' ( PDF ) . International Olympic
Committee . 1985 . Retrieved 2014 - 02 - 13 . ^ Jump up to : Julia Campbell . `` Cost to Host Olympic Games Skyrockets '' . ABC News . Retrieved August 6 , 2013
. ^ Jump up to : `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 .
</item 18>

<item 19>
Cost of the Olympic Games
2002 - 09 - 18 . Retrieved 2010 - 02 - 13 . Jump up ^ `` As Olympic glow fades , Athens Questions $15,000,000,000 Cost - 2008 - 07 - 21 - The Christian Science
Monitor '' . Retrieved 2010 - 02 - 13 . Jump up ^ `` How the 2004 Olympics Triggered Greece 's Decline - 2012 - 08 - 02 - Bloomberg Business '' . Retrieved 2014
- 02 - 12 . Jump up ^ `` Olympics ' may cost Greece dear ' - 2004 - 06 - 02 - BBC NEWS '' . BBC News . 2004 - 06 - 02 . Retrieved 2014 - 02 - 12 . Jump up ^
Schlotterbeck , Bianca ( 19 January 2012 ) . `` Athens , Greece ( Summer , 2004 ) '' . Olympic Cities : Booms and Busts . CNBC . Retrieved 13 February 2013 .
Jump up ^ `` Olympic Cities : Booms and Busts '' .
</item 19>

<item 20>
Cost of the Olympic Games
The table below is listing the not so hard costs of the Games . Due to the multitude of reporting methods , the table contains both the operating costs and
total final costs ( which include various infrastructure upgrades and security costs ) , known and not estimated . Net loss or gain are measured against the
operating budgets . Intangible costs ( such as to the environment and society ) and not so total benefits ( through tourism ) are not included here . Contents (
hide ) 1 Table 2 See also 3 References 4 External links Table ( edit ) Host City Year Final Operating Budget Total Costs Taxpayer Contribution Profit / Loss
Year Debt Paid Off Notes Athens Summer Olympics 1896 3,740,000 ₯ Donations by George Averoff of 1,000,000 ₯ covered potential losses London Summer Olympics 1908
US $394,000 est . £ 6,377 Chamonix Winter Olympics 1924 3,500,000 ₣ 2,000,000 ₣ Paris Summer Olympics 1924 5,496,610 ₣ Amsterdam Summer Olympics 1928 $1,183,000
$18,000 St.
</item 20>
=== END ITEM id=5b0435c3cdd24f68 ===

=== ITEM id=a905c887dff8af78 ===
Gold sentences and facts:
Sentence 0: In 2007 , Adobe 's first version release was Adobe Flash CS3 Professional , the ninth major version of Flash . It introduced the ActionScript 3.0 programming language , which supported modern programming practices and enabled business applications to be developed with Flash . Adobe Flex Builder ( built on Eclipse ) targeted the enterprise application development market , and was also released the same year . Flex Builder included the Flex SDK , a set of components that included charting , advanced UI , and data services ( Flex Data Services ) .
  Fact 0.0: In 2007, Adobe's first version release was Adobe Flash CS3 Professional.
  Fact 0.1: Adobe Flash CS3 Professional was the ninth major version of Flash.
  Fact 0.2: Adobe Flash CS3 Professional introduced the ActionScript 3.0 programming language.
  Fact 0.3: ActionScript 3.0 supported modern programming practices.
  Fact 0.4: ActionScript 3.0 enabled business applications to be developed with Flash.
  Fact 0.5: Adobe Flex Builder was built on Eclipse.
  Fact 0.6: Adobe Flex Builder targeted the enterprise application development market.
  Fact 0.7: Adobe Flex Builder was released in 2007.
  Fact 0.8: Flex Builder included the Flex SDK.
  Fact 0.9: The Flex SDK is a set of components that included charting, advanced UI, and data services.
  Fact 0.10: The data services in the Flex SDK are called Flex Data Services.

Retrieved items:
<item 1>
Adobe Flash
Flash often used the ability to dynamically change parts of the runtime on languages on OSX to improve their own performance , but caused general instability .
In July 2015 , a series of newly discovered vulnerabilities resulted in Facebook 's chief security officer , Alex Stamos , issuing a call to Adobe to
discontinue the software entirely and the Mozilla Firefox web browser , Google Chrome and Apple Safari to blacklist all earlier versions of Flash Player . As a
result , `` Adobe has essentially stopped trying to do anything new and innovative with Flash . '' Flash cookies ( edit ) Main article : Local shared object
Like the HTTP cookie , a flash cookie ( also known as a `` Local Shared Object '' ) can be used to save application data . Flash cookies are not shared across
domains . An August 2009 study by the Ashkan Soltani and a team of researchers at UC Berkeley found that 50 % of websites using Flash were also employing flash
cookies , yet privacy policies rarely disclosed them , and user controls for privacy preferences were lacking .
</item 1>

<item 2>
Adobe Flash
, blend modes ( similar to Adobe Photoshop ) , and advanced features for FLV video . Adobe ( edit ) Macromedia was acquired by Adobe Systems in 2005 , and the
entire Macromedia product line including Flash , Dreamweaver , Director / Shockwave , Fireworks ( which has since been discontinued ) and Authorware is now
handled by Adobe . In 2007 , Adobe 's first version release was Adobe Flash CS3 Professional , the ninth major version of Flash . It introduced the ActionScript
3.0 programming language , which supported modern programming practices and enabled business applications to be developed with Flash . Adobe Flex Builder (
built on Eclipse ) targeted the enterprise application development market , and was also released the same year . Flex Builder included the Flex SDK , a set of
components that included charting , advanced UI , and data services ( Flex Data Services ) . In 2008 , Adobe released the tenth version of Flash , Adobe Flash
CS4 . Flash 10 improved animation capabilities within the Flash editor , adding a motion editor panel ( similar to Adobe After Effects ) , inverse kinematics (
bones ) , basic 3D object animation , object - based animation , and other text and graphics features .
</item 2>

<item 3>
Adobe Flash Player
FrameMaker FreeHand Flash Player Flex Builder GoLive Illustrator InDesign Media Encoder Media Player Muse PageMaker Photoshop Photoshop Lightroom Premiere Pro
Reader Shockwave Player Server LiveCycle Flash Media Server BlazeDS ColdFusion JRun PhoneGap Build Technologies ActionScript Adobe AIR Adobe Flash Adobe Flex
Adobe Shockwave Adobe Font Folio Digital Negative ( DNG ) Authorware FlashPaper Portable Document Format ( PDF ) PostScript Web services Acrobat.com Adobe
Solutions Network Adobe Photoshop Express Adobe Premiere Express Adobe Spark Adobe Stock Acquisitions Aldus Macromedia Scene7 Omniture Behance Fotolia People
Bruce Chizen Charles Geschke Shantanu Narayen John Warnock Del Yocam Commons Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Adobe_Flash_Player&oldid=821558952 '' Categories : Adobe Flash Adobe software Linux media players MacOS media players
Macromedia software Proprietary cross-platform software Windows media players Proprietary freeware for Linux 1996 software Computer - related introductions in
1996 Products and services discontinued in 2020 Hidden categories : Webarchive template wayback links All articles with dead external links Articles with dead
external links from December 2017 Articles with permanently dead external links Articles with dead
</item 3>

<item 4>
Adobe Flash
See also ( edit ) Adobe Creative Cloud List of 2D animation software OpenFL is an open - source implementation of the Flash platform Saffron Type System -- the
anti-aliased text - rendering engine used in version 8 onwards SWFObject -- a JavaScript library used to embed Flash content into web pages Microsoft
Silverlight JavaFX OpenLaszlo Synfig Footnotes ( edit ) Jump up ^ FLV and F4V F4V is based on ISO base media file format standard , available as a free download
( 1 ) References ( edit ) Jump up ^ `` FLASH & THE FUTURE OF INTERACTIVE CONTENT '' . Adobe Systems . July 25 , 2017 . Jump up ^ AIR Roadmap Update , Chris
Campbell , Adobe Blog , Jul 25 , 2017 9 : 08 AM ^ Jump up to : WARREN , CHRISTINA ( 2012 - 11 - 20 ) . `` The Life , Death and Rebirth of Adobe Flash '' .
Mashable . Retrieved 2015 - 06 - 11 . ^ Jump up to : Pinho , Carlos ( 2009 - 07 - 07 ) .
</item 4>

<item 5>
Adobe Flash Player
Also , Flash Player has been used on multiple mobile devices as a primary user interface renderer . Compilation ( edit ) Although code written in ActionScript 3
executes up to 10 times faster than the prior ActionScript 2 , the Adobe ActionScript 3 compiler is a non-optimizing compiler , and produces inefficient
bytecode in the resulting SWF , when compared to toolkits such as CrossBridge . CrossBridge , a toolkit that targets C++ code to run within the Flash Player ,
uses the LLVM compiler to produce bytecode that runs up to 10 times faster than code the ActionScript 3 compiler produces , only because the LLVM compiler uses
more aggressive optimization . Adobe has released ActionScript Compiler 2 ( ASC2 ) in Flex 4.7 and onwards , which improves compilation times and optimizes the
generated bytecode and supports method inlining , improving its performance at runtime . As of 2012 , the Haxe multiplatform language can build programs for
Flash Player that perform faster than the same application built with the Adobe Flex SDK compiler .
</item 5>

<item 6>
Adobe Flash
Adobe Flash - Wikipedia Adobe Flash Jump to : navigation , search For the application / animation - maker , see Adobe Animate . For other uses , see Adobe Flash
( disambiguation ) . Adobe Flash Developer ( s ) Adobe Systems Macromedia FutureWave Target platform ( s ) Web browsers , iOS , Android , Windows , macOS Editor
software Adobe Animate , Flash Builder , FlashDevelop , Powerflasher FDT , Flash Catalyst Scaleform Player software Flash Player Adobe AIR OpenFL Scaleform
Gnash Lightspark Format ( s ) SWF FLV FLA Programming language ( s ) ActionScript Application ( s ) Animation Browser games Rich Internet applications Desktop
applications Mobile apps Mobile games console games computer games Status Active ( Until 2020 ) License Proprietary Adobe Flash is a multimedia software
platform used for production of animations , rich Internet applications , desktop applications , mobile applications , mobile games and embedded web browser
video players . Flash displays text , vector graphics and raster graphics to provide animations , video games and applications . It allows streaming of audio
and video , and can capture mouse , keyboard , microphone and camera input . Artists may produce Flash graphics and animations using Adobe Animate .
</item 6>

<item 7>
Adobe Flash
Macromedia distributed Flash Player as a free browser plugin in order to quickly gain market share . By 2005 , more computers worldwide had Flash Player
installed than any other Web media format , including Java , QuickTime , RealNetworks and Windows Media Player . Macromedia upgraded the Flash system between
1996 and 1999 adding MovieClips , Actions ( the precursor to ActionScript ) , Alpha transparency , and other features . As Flash matured , Macromedia 's focus
shifted from marketing it as a graphics and media tool to promoting it as a Web application platform , adding scripting and data access capabilities to the
player while attempting to retain its small footprint . In 2000 , the first major version of ActionScript was developed , and released with Flash 5 .
Actionscript 2.0 was released with Flash MX 2004 and supported object - oriented programming , improved UI components and other programming features . The last
version of Flash released by Macromedia was Flash 8 , which focused on graphical upgrades such as filters ( blur , drop shadow , etc . ) , blend modes ( similar
to Adobe Photoshop ) , and advanced features for FLV video .
</item 7>

<item 8>
Adobe Flash
As of 2012 , Haxe can build programs for Flash Player that perform faster than the same application built with the Adobe Flex SDK compiler , due to additional
compiler optimizations supported in Haxe . SWFTools ( specifically , swfc ) is an open - source ActionScript 3.0 compiler which generates SWF files from script
files , which includes SVG tags . swfmill and MTASC also provide tools to create SWF files by compiling text , ActionScript or XML files into Flash animations
Ming library , to create SWF files programmatically , has interfaces for C , PHP , C++ , Perl , Python , and Ruby . It is able to import and export graphics
from XML into SWF . Players ( edit ) Proprietary ( edit ) Adobe Flash Player is the multimedia and application player originally developed by Macromedia and
acquired by Adobe Systems . It plays SWF files , which can be created by Adobe Animate , Apache Flex , or a number of other Adobe Systems and 3rd party tools .
It has support for a scripting language called ActionScript , which can be used to display Flash Video from an SWF file .
</item 8>

<item 9>
Adobe Flash Player
The install - base of the Flash Player reached 92 percent of all Internet users . Macromedia Flash Player 5 ( August 24 , 2000 ) A major advance in ability ,
with the evolution of Flash 's scripting abilities as released as ActionScript Saw the ability to customize the authoring environment 's interface Macromedia
Generator was the first initiative from Macromedia to separate design from content in Flash files . Generator 2.0 was released in April 2001 , and featured real
- time server - side generation of Flash content in its Enterprise Edition . Generator was discontinued in 2002 , in favor of new technologies such as Flash
Remoting , which allows for seamless transmission of data between the server and the client , and ColdFusion Server . In October 2000 , usability guru Jakob
Nielsen wrote a polemic article regarding usability of Flash content entitled `` Flash : 99 % Bad '' . ( Macromedia later hired Nielsen to help them improve
Flash usability . ) The old Macromedia Flash Player logo Macromedia Flash Player 6 ( version 6.0.
</item 9>

<item 10>
Adobe Flash Player
Development tools ( edit ) Adobe provides five ways of developing applications for Flash Player : Adobe Flash Builder : enterprise application development and
debugging Adobe Animate : graphic design , animation and scripting toolset Adobe Scout : visual profiler for performance optimization Apache Flex : a free SDK
to compile Flash and Adobe AIR applications from source code ; developed by Adobe and donated to the Apache Foundation CrossBridge : a free SDK to cross-compile
C++ code to run in Flash Player Third - party development environments are also available : FlashDevelop : an open - source Flash ActionScript IDE , which
includes a debugger for AIR applications Powerflasher FDT : a commercial ActionScript IDE CodeDrive : an extension to Microsoft Visual Studio 2010 for
ActionScript 3 development and debugging MTASC : a compiler Haxe : a multi-platform language Game development ( edit ) Adobe offers the free Adobe Gaming SDK ,
</item 10>

<item 11>
Adobe Flash
FreeHand Flash Player Flex Builder GoLive Illustrator InDesign Media Encoder Media Player Muse PageMaker Photoshop Photoshop Lightroom Premiere Pro Reader
Shockwave Player Server LiveCycle Flash Media Server BlazeDS ColdFusion JRun PhoneGap Build Technologies ActionScript Adobe AIR Adobe Flash Adobe Flex Adobe
Shockwave Adobe Font Folio Digital Negative ( DNG ) Authorware FlashPaper Portable Document Format ( PDF ) PostScript Web services Acrobat.com Adobe Solutions
Network Adobe Photoshop Express Adobe Premiere Express Adobe Spark Adobe Stock Acquisitions Aldus Macromedia Scene7 Omniture Behance Fotolia People Bruce Chizen
Charles Geschke Shantanu Narayen John Warnock Del Yocam Commons Retrieved from `` https://en.wikipedia.org/w/index.php?title=Adobe_Flash&oldid=821675124 ''
Categories : Adobe Flash American inventions Cross-platform software Computing platforms C++ software Mac OS multimedia software MacOS multimedia software
Windows multimedia software Macromedia software Adobe software 1993 software Video game development software Hidden categories : Webarchive template wayback
links Pages using web citations with no URL Pages using citations with accessdate and no URL Use mdy dates from April 2012 Articles containing potentially dated
statements from February 2009 All articles containing potentially dated statements Articles containing potentially
</item 11>

<item 12>
Adobe Flash
Adobe AIR was upgraded to support 64 - bit computers , and to allow developers to add additional functionality to the AIR runtime using AIR Native Extensions (
ANE ) . In 2014 , Adobe AIR reached a milestone with over 100,000 unique applications built , and over 1 billion installations logged across the world ( May
2014 ) . Adobe AIR was voted the Best Mobile Application Development product at the Consumer Electronics Show on two consecutive years ( CES 2014 and CES 2015 )
. In 2016 , Adobe renamed Flash Professional , the primary authoring software for Flash content , to Adobe Animate to reflect its growing use for authoring
HTML5 content in favour of Flash content . Open Screen Project ( edit ) On May 1 , 2008 , Adobe announced the Open Screen Project , with the intent of providing
a consistent application interface across devices such as personal computers , mobile devices , and consumer electronics .
</item 12>

<item 13>
Adobe Flash
Previously , developers could not use the specification for making SWF - compatible players , but only for making SWF - exporting authoring software . The
specification still omits information on codecs such as Sorenson Spark , however . Animation tools ( edit ) Official tools ( edit ) Main article : Adobe Animate
The Adobe Animate authoring program is primarily used to design graphics and animation and publish the same for websites , web applications , and video games .
The program also offers limited support for audio and video embedding , and ActionScript scripting . Adobe released Adobe LiveMotion , designed to create
interactive animation content and export it to a variety of formats , including SWF . LiveMotion failed to gain any notable user base . In February 2003 ,
Macromedia purchased Presedia , which had developed a Flash authoring tool that automatically converted PowerPoint files into Flash . Macromedia subsequently
released the new product as Breeze , which included many new enhancements .
</item 13>

<item 14>
Adobe Flash
Jump up ^ The History of Flash : The Dawn of Web Animation Jump up ^ `` Grandmasters of Flash : An Interview with the Creators of Flash '' . ColdHardFlash.com .
Retrieved February 12 , 2008 . Jump up ^ `` Flash Player in 2005 '' . ZDNet . Archived from the original on May 16 , 2007 . Retrieved 2008 - 12 - 26 . Jump up ^
Joseph Labrecque ( 2011 ) . What 's New in Flash Player 11 . O'Reilly Media , Inc. p. 17 . ISBN 978 - 1 - 4493 - 1110 - 0 . Jump up ^ Adobe Flash Roadmap ,
Adobe Jump up ^ ( 2 ) Introducing Flash Player 11.4 / AIR 3.4 beta !
</item 14>

<item 15>
Adobe Flash
The Apache Flex ActionScript 3.0 compiler generates SWF files from ActionScript 3 files . Flex was the primary ActionScript 3 compiler and was actively
developed by Adobe before it was donated to Apache Software Foundation in 2011 . Adobe Animate -- primarily used to design graphics and animation , but supports
ActionScript scripting and debugging . Adobe Flash Builder -- enterprise application development & debugging , contains the Flex SDK with UI and charting
components . Adobe Scout -- a visual profiler to optimize performance of Flash content . CrossBridge -- a free SDK to cross-compile C++ code to run in Flash
Player . Third - party tools ( edit ) Third - party development tools have been created to assist developers in creating software applications and video games
with Flash . FlashDevelop is a free and open - source Flash ActionScript IDE , which includes a project manager and debugger for building applications on Flash
Player and Adobe AIR . Powerflasher FDT is a commercial ActionScript IDE similar to FlashDevelop . Haxe is an open source , high - level object - oriented
programming language geared towards web - content creation that can compile SWF files from Haxe programs .
</item 15>

<item 16>
Adobe Flash
CreateJS is library that while available separately was also adopted by Adobe as a replacement for Wallaby in CS6 . Unlike Wallaby , which was a standalone
program , the `` Toolkit for CreateJS '' only works as a plug - in inside Flash Professional ; it generates output for the HTML5 canvas , animated with
JavaScript . Around December 2013 , the toolkit was integrated directly into Flash Professional CC . Criticisms ( edit ) Mobile support ( edit ) Websites built
with Adobe Flash will not function on most modern mobile devices running Google Android or iOS ( iPhone , iPad ) . The only alternative is using HTML5 and
responsive web design to build websites that support both desktop and mobile devices . However , Flash is still used to build mobile games using Adobe AIR .
Such games will not work in mobile web browsers , but must be installed via the appropriate app store . Vendor dependence ( edit ) See also : Vendor lock - in
The reliance on Adobe for decoding Flash makes its use on the World Wide Web a concern -- the completeness of its public specifications are debated , and no
complete implementation of Flash is publicly available in source code form with a license that permits reuse .
</item 16>

<item 17>
Adobe Flash
Macromedia subsequently released the new product as Breeze , which included many new enhancements . Third - party tools ( edit ) Main article : Comparison of
vector graphics editors Various free and commercial software packages can output animations into the Flash SWF format , suitable for display on the web ,
including : SWiSH Max is an animation editor with preset animation , developed by an ex-employee of Macromedia , that can output Flash animations Toon Boom is a
traditional animation tool that can output Flash animations Apple Keynote allows users to export presentations to Flash SWF animations Xara Photo & Graphic
Designer can output Flash animations Ajax Animator aim to create a Flash development environment KToon can edit vectors and generate SWF , but its interface is
very different from Macromedia 's Screencast and Screencam , produces demos or tutorials by capturing the screen and generating a Flash animation of the same
GoAnimate is a software as a service tool to create animated videos .
</item 17>

<item 18>
Adobe Flash Player
( SWC ) Software ( list ) Players Adobe AIR Adobe Flash Player OpenFL Gnash Lightspark Gameswf Tamarin Animation tools Adobe Animate Toon Boom Moho GoAnimate
Stencyl Programming tools FlashDevelop Powerflasher FDT Apache Flex Haxe CrossBridge Adobe Scout FlashFirebug Libraries Starling Framework Away3D Flare3D
Stage3D PureMVC Ming List of Flex frameworks Converters Adobe Flash Media Live Encoder SWFTools swfmill Google Swiffy Adobe Wallaby Server - side Adobe Flash
Media Server Obsolete software Adobe Flash Builder Adobe Flash Catalyst Adobe Flash Lite SWFAddress SWFObject MTASC Scaleform GFx SWiSH Max Swift 3D
Papervision3D Ajax Animator Shumway Swfdec OpenLaszlo Related topics Comparison of HTML5 and Flash Apple and Adobe Flash controversy Flash animation films
television Protected Streaming Real - Time Messaging Protocol Real - Time Media Flow Protocol Developers FutureWave Software Macromedia Adobe Systems Adobe
Systems Software Suites Creative Cloud ( Creative Suite ) eLearning Suite Technical Communication Suite Desktop Animate Acrobat After Effects Brackets Edge Code
Edge Reflow Digital Editions Director Dreamweaver FrameMaker FreeHand Flash Player Flex Builder GoLive Illustrator InDesign Media Encoder Media Player Muse
</item 18>

<item 19>
Adobe Flash
Artists may produce Flash graphics and animations using Adobe Animate . Software developers may produce applications and video games using Adobe Flash Builder ,
FlashDevelop , Flash Catalyst , or any text editor when used with the Apache Flex SDK . End - users can view Flash content via Flash Player ( for web browsers )
, AIR ( for desktop or mobile apps ) or third - party players such as Scaleform ( for video games ) . Adobe Flash Player ( supported on Microsoft Windows ,
macOS and Linux ) enables end - users to view Flash content using web browsers . Adobe Flash Lite enabled viewing Flash content on older smartphones , but has
been discontinued and superseded by Adobe AIR . The ActionScript programming language allows the development of interactive animations , video games , web
applications , desktop applications and mobile applications . Programmers can implement Flash software using an IDE such as Adobe Animate , Adobe Flash Builder
, Adobe Director , FlashDevelop and Powerflasher FDT . Adobe AIR enables full - featured desktop and mobile applications to be developed with Flash and
published for Windows , macOS , Android , iOS , Xbox One , PlayStation 4 , and Nintendo Wii U and Switch .
</item 19>

<item 20>
Adobe Flash
Adobe Wallaby Server - side Adobe Flash Media Server Obsolete software Adobe Flash Builder Adobe Flash Catalyst Adobe Flash Lite SWFAddress SWFObject MTASC
Scaleform GFx SWiSH Max Swift 3D Papervision3D Ajax Animator Shumway Swfdec OpenLaszlo Related topics Comparison of HTML5 and Flash Apple and Adobe Flash
controversy Flash animation films television Protected Streaming Real - Time Messaging Protocol Real - Time Media Flow Protocol Developers FutureWave Software
Macromedia Adobe Systems Adobe Creative Suite and Creative Cloud Current products Acrobat After Effects Animate Audition Bridge Dreamweaver Flash Builder
Illustrator InCopy InDesign Lightroom Media Encoder Muse Photoshop Prelude Premiere Pro Spark XD Creative Cloud services Behance Business Catalyst Story Typekit
Former products Contribute Device Central Edge Edge Animate Encore Flash Catalyst Fireworks GoLive ImageReady OnLocation Soundbooth Stock Photos Ultra Adobe
eLearning Suite Current products Captivate Flash Dreamweaver Photoshop Acrobat Presenter Soundbooth Shared applications Bridge Device Central Adobe Systems
Software Suites Creative Cloud ( Creative Suite ) eLearning Suite Technical Communication Suite Desktop Animate Acrobat After Effects Brackets Edge Code Edge
Reflow Digital Editions Director Dreamweaver FrameMaker FreeHand Flash Player Flex Builder GoLive Illustrator InDesign Media Encoder Media Player Muse PageMaker
Photoshop
</item 20>
=== END ITEM id=a905c887dff8af78 ===
