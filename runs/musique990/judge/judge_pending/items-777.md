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

=== ITEM id=dde883935a6477a3 ===
Gold sentences and facts:
Sentence 0: During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
  Fact 0.0: Bogart had a film career of almost 30 years.
  Fact 0.1: Bogart appeared in more than 75 feature films.
  Fact 0.2: In 1999, the American Film Institute ranked Bogart as the greatest male star of Classic American cinema.
  Fact 0.3: Over his career, Bogart received three Academy Award nominations for Best Actor.
  Fact 0.4: Bogart won one Academy Award for Best Actor, for The African Queen.
Sentence 1: Bold Venture was a syndicated radio series starring Humphrey Bogart and Lauren Bacall that aired from 1951 to 1952. Morton Fine and David Friedkin scripted the taped series for Bogart's Santana Productions.
  Fact 1.0: Bold Venture was a syndicated radio series starring Humphrey Bogart and Lauren Bacall.
  Fact 1.1: Bold Venture aired from 1951 to 1952.
  Fact 1.2: Morton Fine and David Friedkin scripted the taped series.
  Fact 1.3: The taped series was made for Bogart's Santana Productions.

Retrieved items:
<item 1>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 1>

<item 2>
How Little We Know
``How Little We Know ''is a song written by written by Hoagy Carmichael and Johnny Mercer for the 1944 film To Have and Have Not, where it is performed by the
character`` Slim'' played by Lauren Bacall. A young Andy Williams recorded the song for the film as a possible alternative track to dub Bacall's low voice.
Bacall said they used her singing. After the film's release it was a hit recording sung by Judy Johnson.
</item 2>

<item 3>
The Movie Song Album
The Movie Song Album is a 1966 studio album by Tony Bennett. The album consists of songs from films, opening with the theme from "The Oscar", in which Bennett
had recently appeared. With this project of such high quality of song material and collaborators, he was to describe the album in his autobiography as his "all
time favorite record".
</item 3>

<item 4>
Humphrey Bogart
During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male
star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
</item 4>

<item 5>
The Gift of Love
The Gift of Love is a 1958 DeLuxe Color in CinemaScope film directed by Jean Negulesco and starring Lauren Bacall and Robert Stack.
</item 5>

<item 6>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 6>

<item 7>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 7>

<item 8>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 8>

<item 9>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 9>

<item 10>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 10>

<item 11>
Everywoman's Husband
Everywoman's Husband is a 1918 American silent drama film directed by Gilbert P. Hamilton and starring Gloria Swanson. A print of the film is preserved at the
UCLA Film and Television Archive.
</item 11>

<item 12>
All the King's Men (1949 film)
All the King's Men is a 1949 American film noir written, produced, and directed by Robert Rossen. It is based on the Robert Penn Warren novel of the same name.
The triple Oscar-winning production features Broderick Crawford in the role of the ambitious and sometimes ruthless politician, Willie Stark.
</item 12>

<item 13>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 13>

<item 14>
70th Academy Awards
The winners were announced during the awards ceremony on March 23, 1998. With eleven awards, Titanic tied with Ben - Hur for the most academy awards in Oscar
history. It also became the first film to win Best Picture without a screenplay nomination since 1965's The Sound of Music. Best Actress winner Helen Hunt was
the first performer to win an Oscar while concurrently starring in a television series; Jack Nicholson became the fourth performer to win at least three acting
Oscars. Both won for their roles in As Good as it Gets, making it the seventh film to win both lead acting awards. Nominated for their performances as Rose
DeWitt Bukater in Titanic, Best Actress nominee Kate Winslet and Best Supporting Actress nominee Gloria Stuart became the first pair of actress nominated for
portraying the same character in the same film. At age 87, Stuart also became the oldest performer nominated for a competitive Oscar.
</item 14>

<item 15>
Oscar Saul
Oscar Saul (December 26, 1912, New York City – May 23, 1994, Los Angeles) was an American writer. Saul wrote or collaborated on the screenplays for numerous
movies from the 1940s through to the early 1980s. His best-known work was on the screen adaptation of Tennessee Williams' "A Streetcar Named Desire".
</item 15>

<item 16>
Bold Venture
Bold Venture was a syndicated radio series starring Humphrey Bogart and Lauren Bacall that aired from 1951 to 1952. Morton Fine and David Friedkin scripted the
taped series for Bogart's Santana Productions.
</item 16>

<item 17>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 17>

<item 18>
The Paradine Case
The Paradine Case is a 1947 American film noir courtroom drama film, set in England, directed by Alfred Hitchcock and produced by David O. Selznick. The
screenplay was written by Selznick and an uncredited Ben Hecht, from an adaptation by Alma Reville and James Bridie of the novel by Robert Smythe Hichens. The
film stars Gregory Peck, Ann Todd, Alida Valli, Charles Laughton, Charles Coburn, Ethel Barrymore and Louis Jourdan. It tells of an English barrister who falls
in love with a woman who is accused of murder, and how it affects his relationship with his wife.
</item 18>

<item 19>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 19>

<item 20>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 20>
=== END ITEM id=dde883935a6477a3 ===

=== ITEM id=723ff5289c106f20 ===
Gold sentences and facts:
Sentence 0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 0.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 0.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 0.2: The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.
  Fact 0.3: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 0.4: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 1: An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
  Fact 1.0: An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam.
  Fact 1.1: An Phú is on the border with Cambodia.
  Fact 1.2: An Phú juts out at the western edge of Vietnam into Cambodia.
  Fact 1.3: As of 2003, the An Phú district had a population of 178,613.
  Fact 1.4: The An Phú district covers an area of 226 km².
  Fact 1.5: The An Phú district capital lies at An Phú town.
Sentence 2: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands and the Paracel Islands.
  Fact 2.0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam.
  Fact 2.1: The Zone 5 Military Museum covers all Vietnamese resistance to foreign occupation from the Chinese occupation.
  Fact 2.2: The Zone 5 Military Museum covers the First Indochina War with the French.
  Fact 2.3: The Zone 5 Military Museum covers the Vietnam War.
  Fact 2.4: The Zone 5 Military Museum covers the current standoff with China over the Spratly Islands and the Paracel Islands.

Retrieved items:
<item 1>
Museum of Trade Ceramics
The Museum of Trade Ceramics is located in Hoi An, central Vietnam. It is a museum showcasing the origins and history of the town and the region in the context
of historic trade and relationships with foreign nations such as China, India, Japan, the Philippines and Thailand. The building housing the museum is itself an
attractively restored traditional wooden house of Hoi An's old quarter, which, on account of design similarity and a historically significant local Japanese
trading community, is likened to those of Kyoto.
</item 1>

<item 2>
Phù Yên District
Phú Yên is a rural district of Sơn La Province in the Northwest region of Vietnam. As of 2003, the district had a population of 103,459. The district covers an
area of 1,227 km². The district capital lies at Phú Yên.
</item 2>

<item 3>
An Phú District
An Phú is a district of An Giang Province in the Mekong Delta region of Vietnam on the border with Cambodia. An Phú juts out at the western edge of Vietnam into
Cambodia. As of 2003 the district had a population of 178,613. The district covers an area of 226 km². The district capital lies at An Phú town.
</item 3>

<item 4>
Northeast (Vietnam)
The northern part junction with Vietnam-China border are the plateau (highland) turns from west to east are: Bắc Hà, Quản Bạ, Đồng Văn. Two first plateau has an
average elevation of 1000-1200m. Đồng Văn Plateau is 1600m. River and stream flowing through the plateau created a long and deep canyons. There are also some
small plain, which is Thất Khê, Lạng Sơn, Lộc Bình, Cao Bằng.
</item 4>

<item 5>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 5>

<item 6>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 6>

<item 7>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 7>

<item 8>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 8>

<item 9>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 9>

<item 10>
Thới Bình District
Thới Bình is a rural district of Cà Mau Province in the Mekong Delta region of Vietnam. As of 2003 the district had a population of 138,763. The district covers
an area of 631 km². The district capital lies at Thới Bình. Thới Bình borders U Minh District to the west, Kiên Giang Province to the north, Bạc Liêu Province
to the east and northeast, and Cà Mau to the south.
</item 10>
=== END ITEM id=723ff5289c106f20 ===

=== ITEM id=f4b3f1a50b40ba4b ===
Gold sentences and facts:
Sentence 0: A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching activities and revenue for local communities.[citation needed]
  Fact 0.0: A variety of industries benefit from hunting.
  Fact 0.1: A variety of industries support hunting on economic grounds.
  Fact 0.2: In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist.
  Fact 0.3: While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps.
  Fact 0.4: Safari hunters are more likely to use remote areas, which are uninviting to the typical ecotourist.
  Fact 0.5: Advocates argue that safari hunters allow for anti-poaching activities.
  Fact 0.6: Advocates argue that safari hunters provide revenue for local communities.
Sentence 1: Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
  Fact 1.0: Ruaha National Park is the largest national park in Tanzania.
  Fact 1.1: The addition of the Usangu Game Reserve and other important wetlands to Ruaha National Park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi).
  Fact 1.2: Ruaha National Park is the largest park in Tanzania and East Africa.

Retrieved items:
<item 1>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 1>

<item 2>
Labanoras Regional Park
Labanoras Regional Park, established in 1992, is located 80 kilometers northeast of Lithuania's capital, Vilnius. Covering 553 hectares, it is the largest
regional park in the country.
</item 2>

<item 3>
Nairobi
Nairobi (/ naɪˈroʊbi /; locally (naɪˈroːbi)) is the capital and largest city of Kenya. The name comes from the Maasai phrase Enkare Nairobi, which translates to
``cool water '', a reference to the Nairobi River which flows through the city. The city proper has a population of 3,138,369, while the metropolitan area has a
population of 6,547,547. The city is popularly referred to as the Green City in the Sun. Nairobi is famous for being the only city in the world that hosts a
national park, the Nairobi national Park.
</item 3>

<item 4>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 4>

<item 5>
Hunting
A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one
hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented
camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching
activities and revenue for local communities.[citation needed]
</item 5>

<item 6>
List of national parks of the United States
Twenty - eight states have national parks, as do the territories of American Samoa and the United States Virgin Islands. California has the most (nine),
followed by Alaska (eight), Utah (five), and Colorado (four). The largest national park is Wrangell -- St. Elias in Alaska: at over 8 million acres (32,375 km),
it is larger than each of the nine smallest states. The next three largest parks are also in Alaska. The smallest park is Gateway Arch National Park, Missouri,
at approximately 192.83 acres (0.7804 km). The total area protected by national parks is approximately 52.2 million acres (211,000 km), for an average of 870
thousand acres (3,500 km) but a median of only 229 thousand acres (930 km).
</item 6>

<item 7>
Katavi National Park
Katavi National Park is a Tanzanian national park created in 1974 and is located in Katavi Region, Tanzania. It is a very remote park that is less frequently
visited than other Tanzanian national parks. The park is approximately in area, which makes it the third largest national park in Tanzania. The park encompasses
the Katuma River and the seasonal Lake Katavi and Lake Chada floodplains.
</item 7>

<item 8>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 8>

<item 9>
Ruaha National Park
Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased
its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
</item 9>

<item 10>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 10>
=== END ITEM id=f4b3f1a50b40ba4b ===

=== ITEM id=51b4b5570de1939c ===
Gold sentences and facts:
Sentence 0: Consequences of the Black Death included a series of religious, social, and economic upheavals, which had profound effects on the course of European history. The Black Death was one of the most devastating pandemics in human history, peaking in Europe between 1347 and 1350 with 30% to 65% of the population killed. It reduced world population from an estimated 450 million to between 350 and 375 million. It took 80 and in some areas more than 150 years for Europe's population to recover.
  Fact 0.0: Consequences of the Black Death included a series of religious, social, and economic upheavals.
  Fact 0.1: These upheavals had profound effects on the course of European history.
  Fact 0.2: The Black Death was one of the most devastating pandemics in human history.
  Fact 0.3: The Black Death peaked in Europe between 1347 and 1350.
  Fact 0.4: The Black Death killed 30% to 65% of Europe's population.
  Fact 0.5: The Black Death reduced world population from an estimated 450 million to between 350 and 375 million.
  Fact 0.6: It took 80 years, and in some areas more than 150 years, for Europe's population to recover.
Sentence 1: The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12 billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
  Fact 1.0: The Marshall Plan, officially the European Recovery Program (ERP), was an American initiative to aid Western Europe.
  Fact 1.1: The United States gave over $12 billion (nearly $100 billion in 2016 US dollars) in economic assistance under the Marshall Plan.
  Fact 1.2: The economic assistance was to help rebuild Western European economies after the end of World War II.
  Fact 1.3: The Marshall Plan was in operation for four years beginning on April 3, 1948.
  Fact 1.4: The goals of the United States in the Marshall Plan were to rebuild war-torn regions.
  Fact 1.5: The goals of the United States in the Marshall Plan included removing trade barriers, modernizing industry, improving European prosperity, and preventing the spread of Communism.
  Fact 1.6: The Marshall Plan required a lessening of interstate barriers.
  Fact 1.7: The Marshall Plan required a dropping of many regulations.
  Fact 1.8: The Marshall Plan encouraged an increase in productivity, trade union membership, and the adoption of modern business procedures.

Retrieved items:
<item 1>
Slavs
The first half of the 20th century in Russia and the Soviet Union was marked by a succession of wars, famines and other disasters, each accompanied by
large-scale population losses. Stephen J. Lee estimates that, by the end of World War II in 1945, the Russian population was about 90 million fewer than it
could have been otherwise.
</item 1>

<item 2>
Black Death
The Black Death ravaged much of the Islamic world. Plague was present in at least one location in the Islamic world virtually every year between 1500 and 1850.
Plague repeatedly struck the cities of North Africa. Algiers lost 30 to 50 thousand inhabitants to it in 1620–21, and again in 1654–57, 1665, 1691, and 1740–42.
Plague remained a major event in Ottoman society until the second quarter of the 19th century. Between 1701 and 1750, thirty-seven larger and smaller epidemics
were recorded in Constantinople, and an additional thirty-one between 1751 and 1800. Baghdad has suffered severely from visitations of the plague, and sometimes
two-thirds of its population has been wiped out.
</item 2>

<item 3>
Black Death
The plague disease, caused by Yersinia pestis, is enzootic (commonly present) in populations of fleas carried by ground rodents, including marmots, in various
areas including Central Asia, Kurdistan, Western Asia, Northern India and Uganda. Due to climate change in Asia, rodents began to flee the dried out grasslands
to more populated areas, spreading the disease. Nestorian graves dating to 1338 -- 1339 near Lake Issyk Kul in Kyrgyzstan have inscriptions referring to plague
and are thought by many epidemiologists to mark the outbreak of the epidemic, from which it could easily have spread to China and India. In October 2010,
medical geneticists suggested that all three of the great waves of the plague originated in China. In China, the 13th - century Mongol conquest caused a decline
in farming and trading. However, economic recovery had been observed at the beginning of the 14th century. In the 1330s, a large number of natural disasters and
plagues led to widespread famine, starting in 1331, with a deadly plague arriving soon after.
</item 3>

<item 4>
Molotov–Ribbentrop Pact
[b] Imports of Soviet goods to Germany fell to 223 million Reichsmarks in 1934 as the more isolationist Stalinist regime asserted power and the abandonment of
post–World War I Treaty of Versailles military controls decreased Germany's reliance on Soviet imports.[clarification needed]
</item 4>

<item 5>
Black Death
Late outbreaks in central Europe included the Italian Plague of 1629–1631, which is associated with troop movements during the Thirty Years' War, and the Great
Plague of Vienna in 1679. Over 60% of Norway's population died in 1348–50. The last plague outbreak ravaged Oslo in 1654.
</item 5>

<item 6>
Debt-to-GDP ratio
In 2016, United States public debt - to - GDP ratio was at 104.8%. The level of public debt in Japan 2013 was 243.2% of GDP, in China 22.4% and in India 66.7%,
according to the IMF, while the public debt - to - GDP ratio at the end of the 2nd quarter of 2016 was at 70.1% of GDP in Germany, 89.1% in the United Kingdom,
98.2% in France and 135.5% in Italy, according to Eurostat.
</item 6>

<item 7>
Black Death
Other forms of plague have been implicated by modern scientists. The modern bubonic plague has a mortality rate of 30–75% and symptoms including fever of 38–41
°C (100–106 °F), headaches, painful aching joints, nausea and vomiting, and a general feeling of malaise. Left untreated, of those that contract the bubonic
plague, 80 percent die within eight days. Pneumonic plague has a mortality rate of 90 to 95 percent. Symptoms include fever, cough, and blood-tinged sputum. As
the disease progresses, sputum becomes free flowing and bright red. Septicemic plague is the least common of the three forms, with a mortality rate near 100%.
Symptoms are high fevers and purple skin patches (purpura due to disseminated intravascular coagulation). In cases of pneumonic and particularly septicemic
plague, the progress of the disease is so rapid that there would often be no time for the development of the enlarged lymph nodes that were noted as buboes.
</item 7>

<item 8>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 8>

<item 9>
The Black Death (novel)
The Black Death is a Gothic novel by author Basil Copper. It was originally announced for publication by Arkham House but was ultimately published by Fedogan &
Bremer in 1992 in an edition of 1,000 copies of which 100 were numbered and signed by the author and illustrator.
</item 9>

<item 10>
History of the United States public debt
Debt held by the public was $15.05 billion or 16.5% of GDP in 1930. When Franklin D. Roosevelt took office in 1933, the public debt was almost $20 billion, 20%
of GDP. Decreased tax revenues and spending on social programs during the Great Depression increased the debt and by 1936, the public debt had increased to
$33.7 billion, approximately 40% of GDP. During its first term, the Roosevelt administration ran large annual deficits of between 2 and 5% of GDP. By 1939, the
debt held by the public had increased to $39.65 billion or 43% of GDP. The buildup and involvement in World War II during the presidencies of F.D. Roosevelt and
Harry S. Truman led to the largest increase in public debt. Public debt rose over 100% of GDP to pay for the mobilization before and during the war. Public debt
was $251.43 billion or 112% of GDP at the conclusion of the war in 1945 and was $260 billion in 1950.
</item 10>

<item 11>
Modern history
It is possible that around 62 million people died in the war; estimates vary greatly. About 60% of all casualties were civilians, who died as a result of
disease, starvation, genocide (in particular, the Holocaust), and aerial bombing. The former Soviet Union and China suffered the most casualties. Estimates
place deaths in the Soviet Union at around 23 million, while China suffered about 10 million. No country lost a greater portion of its population than Poland:
approximately 5.6 million, or 16%, of its pre-war population of 34.8 million died.
</item 11>

<item 12>
List of states and territories of the United States by population
As of April 1, 2010, the date of the 2010 United States Census, the nine most populous U.S. states contain slightly more than half of the total population. The
25 least populous states contain less than one - sixth of the total population. California, the most populous state, contains more people than the 21 least
populous states combined.
</item 12>

<item 13>
Black Death
Epidemics that may have included plague killed an estimated 25 million Chinese and other Asians during the 15 years before it reached Constantinople in 1347.
</item 13>

<item 14>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 14>

<item 15>
Black Death
In 1466, perhaps 40,000 people died of the plague in Paris. During the 16th and 17th centuries, the plague was present in Paris around 30 per cent of the time.
The Black Death ravaged Europe for three years before it continued on into Russia, where the disease was present somewhere in the country 25 times between 1350
to 1490. Plague epidemics ravaged London in 1563, 1593, 1603, 1625, 1636, and 1665, reducing its population by 10 to 30% during those years. Over 10% of
Amsterdam's population died in 1623–25, and again in 1635–36, 1655, and 1664. Plague occurred in Venice 22 times between 1361 and 1528. The plague of 1576–77
killed 50,000 in Venice, almost a third of the population.
</item 15>

<item 16>
Szlachta
Poland's nobility were also more numerous than those of all other European countries, constituting some 10–12% of the total population of historic
Polish–Lithuanian Commonwealth also some 10–12% among ethnic Poles on ethnic Polish lands (part of Commonwealth), but up to 25% of all Poles worldwide (szlachta
could dispose more of resources to travels and/or conquering), while in some poorer regions (e.g., Mazowsze, the area centred on Warsaw) nearly 30%. However,
according to  szlachta comprised around 8% of the total population in 1791 (up from 6.6% in the 16th century), and no more than 16% of the Roman Catholic
(mostly ethnically Polish) population. It should be noted, though, that Polish szlachta usually incorporated most local nobility from the areas that were
absorbed by Poland–Lithuania (Ruthenian boyars, Livonian nobles, etc.)
</item 16>

<item 17>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 17>

<item 18>
Black Death
It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of
reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary
by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually
extrapolated from figures from the clergy.
</item 18>

<item 19>
Ethiopia
Ethiopia's population has grown from 33.5 million in 1983 to 87.9 million in 2014. The population was only about 9 million in the 19th century. The 2007
Population and Housing Census results show that the population of Ethiopia grew at an average annual rate of 2.6% between 1994 and 2007, down from 2.8% during
the period 1983–1994. Currently, the population growth rate is among the top ten countries in the world. The population is forecast to grow to over 210 million
by 2060, which would be an increase from 2011 estimates by a factor of about 2.5.
</item 19>

<item 20>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 20>

<item 21>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or simply the Plague, was one of the most devastating pandemics in human history, resulting
in the deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in
several forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects
on the course of European history.
</item 21>

<item 22>
Black Death
The Black Death is thought to have originated in the arid plains of Central Asia, where it then travelled along the Silk Road, reaching Crimea by 1343. From
there, it was most likely carried by Oriental rat fleas living on the black rats that were regular passengers on merchant ships. Spreading throughout the
Mediterranean and Europe, the Black Death is estimated to have killed 30 -- 60% of Europe's total population. In total, the plague may have reduced the world
population from an estimated 450 million down to 350 -- 375 million in the 14th century. The world population as a whole did not recover to pre-plague levels
until the 17th century. The plague recurred occasionally in Europe until the 19th century.
</item 22>

<item 23>
Acral necrosis
Acral necrosis is a symptom common in bubonic plague. The striking black discoloration of skin and tissue, primarily on the extremities (``acral ''), is
commonly thought to have given rise to the name`` Black Death,'' associated both with the disease and the pandemic which occurred in the 14th century. The term
in fact came from the figural sense of ``black '', that is ghastly, lugubrious or dreadful.
</item 23>

<item 24>
Bermuda
Because of its limited land area, Bermuda has had difficulty with over-population. In the first two centuries of settlement, it relied on steady human
emigration to keep the population manageable.[citation needed] Before the American Revolution more than ten thousand Bermudians (over half of the total
population through the years) gradually emigrated, primarily to the Southern United States. As Great Britain displaced Spain as the dominant European imperial
power, it opened up more land for colonial development. A steady trickle of outward migration continued. With seafaring the only real industry in the early
decades, by the end of the 18th century, at least a third of the island's manpower was at sea at any one time.
</item 24>

<item 25>
Aftermath of World War II
At the end of the war, millions of people were dead and millions homeless, the European economy had collapsed, and much of the European industrial
infrastructure had been destroyed. The Soviet Union, too, had been heavily affected. In response, in 1947, U.S. Secretary of State George Marshall devised the
``European Recovery Program '', which became known as the Marshall Plan. Under the plan, during 1948 -- 1952 the United States government allocated US $13
billion (US $139 billion in 2016 dollars) for the reconstruction of Western Europe.
</item 25>

<item 26>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 26>

<item 27>
Black Death
The historian Francis Aidan Gasquet wrote about the 'Great Pestilence' in 1893 and suggested that "it would appear to be some form of the ordinary Eastern or
bubonic plague". He was able to adopt the epidemiology of the bubonic plague for the Black Death for the second edition in 1908, implicating rats and fleas in
the process, and his interpretation was widely accepted for other ancient and medieval epidemics, such as the Justinian plague that was prevalent in the Eastern
Roman Empire from 541 to 700 CE.
</item 27>

<item 28>
Infant mortality
The vast majority of research conducted in the late twentieth and early twenty - first century indicates that African - American infants are more than twice as
likely to die in their first year of life than white infants. Although following a decline from 13.63 to 11.46 deaths per 1000 live births from 2005 to 2010,
non-Hispanic black mothers continued to report a rate 2.2 times as high as that for non-Hispanic white mothers.
</item 28>

<item 29>
Indigenous peoples of the Americas
Various theories for the decline of the Native American populations emphasize epidemic diseases, conflicts with Europeans, and conflicts among warring tribes.
Scholars now believe that, among the various contributing factors, epidemic disease was the overwhelming cause of the population decline of the American
natives. Some believe that after first contacts with Europeans and Africans, Old World diseases caused the death of 90 to 95% of the native population of the
New World in the following 150 years. Smallpox killed up to one third of the native population of Hispaniola in 1518. By killing the Incan ruler Huayna Capac,
smallpox caused the Inca Civil War. Smallpox was only the first epidemic. Typhus (probably) in 1546, influenza and smallpox together in 1558, smallpox again in
1589, diphtheria in 1614, measles in 1618—all ravaged the remains of Inca culture.
</item 29>

<item 30>
Thuringia
During the Middle Ages, Thuringia was situated at the border between Germanic and Slavic territories, marked by the Saale river. The Ostsiedlung movement led to
the assimilation of Slavic people between the 11th and the 13th century under German rule. The population growth increased during the 18th century and stayed
high until World War I, before it slowed within the 20th century and changed to a decline since 1990. Since the beginning of Urbanisation around 1840, the
Thuringian cities have higher growth rates resp. smaller rates of decline than rural areas (many villages lost half of their population since 1950, whereas the
biggest cities (Erfurt and Jena) keep growing).
</item 30>

<item 31>
One-child policy
Although the fertility rate began to decline, the Chinese government observed the global debate over a possible overpopulation catastrophe suggested by
organizations such as Club of Rome and Sierra Club. While visiting Europe in 1979, one of the top Chinese officials, Song Jian, read two influential books of
the movement, The Limits to Growth and A Blueprint for Survival. With a group of mathematicians, Song determined the correct population of China to be 700
million. A plan was prepared to reduce China's population to the desired level by 2080, with the one - child policy as one of the main instruments of social
engineering. In spite of some criticism inside the party, the plan (also referred to as the Family Planning Policy) was officially adopted in 1979. The plan
called for families to have one child each in order to curb a then - surging population and limit the demands for water and other resources, as well as to
alleviate social, economic, and environmental problems in China. The policy was formally implemented as a temporary measure on September 18, 1980.
</item 31>

<item 32>
Black Death
In 1348, the plague spread so rapidly that before any physicians or government authorities had time to reflect upon its origins, about a third of the European
population had already perished. In crowded cities, it was not uncommon for as much as 50% of the population to die. The disease bypassed some areas, and the
most isolated areas were less vulnerable to contagion. Monks and priests were especially hard hit since they cared for victims of the Black Death.
</item 32>

<item 33>
Consequences of the Black Death
Consequences of the Black Death included a series of religious, social, and economic upheavals, which had profound effects on the course of European history.
The Black Death was one of the most devastating pandemics in human history, peaking in Europe between 1347 and 1350 with 30% to 65% of the population killed. It
reduced world population from an estimated 450 million to between 350 and 375 million. It took 80 and in some areas more than 150 years for Europe's population
to recover.
</item 33>

<item 34>
Greece
Greece was eventually occupied by the Nazis who proceeded to administer Athens and Thessaloniki, while other regions of the country were given to Nazi Germany's
partners, Fascist Italy and Bulgaria. The occupation brought about terrible hardships for the Greek civilian population. Over 100,000 civilians died of
starvation during the winter of 1941–1942, tens of thousands more died because of reprisals by Nazis and collaborators, the country's economy was ruined and the
great majority of Greek Jews were deported and murdered in Nazi concentration camps. The Greek Resistance, one of the most effective resistance movements in
Europe fought vehemently against the Nazis and their collaborators. The German occupiers committed numerous atrocities, mass executions, and wholesale slaughter
of civilians and destruction of towns and villages in reprisals. In the course of the concerted anti-guerrilla campaign, hundreds of villages were
systematically torched and almost 1,000,000 Greeks left homeless. In total, the Germans executed some 21,000 Greeks, the Bulgarians 40,000 and the Italians
9,000.
</item 34>

<item 35>
United Nations Population Fund
In America, nonprofit organizations like Friends of UNFPA (formerly Americans for UNFPA) worked to compensate for the loss of United States federal funding by
raising private donations.
</item 35>

<item 36>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 36>

<item 37>
Black Death in England
The Black Death was a bubonic plague pandemic, which reached England in June 1348. It was the first and most severe manifestation of the Second Pandemic, caused
by Yersinia pestis bacteria. The term ``Black Death ''was not used until the late 17th century.
</item 37>

<item 38>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 38>

<item 39>
United Nations Population Fund
In January 2009 President Barack Obama restored US funding to UNFPA, saying in a public statement that he would "look forward to working with Congress to
restore US financial support for the UN Population Fund. By resuming funding to UNFPA, the US will be joining 180 other donor nations working collaboratively to
reduce poverty, improve the health of women and children, prevent HIV/AIDS and provide family planning assistance to women in 154 countries."
</item 39>

<item 40>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 40>

<item 41>
Black Death
Medical knowledge had stagnated during the Middle Ages. The most authoritative account at the time came from the medical faculty in Paris in a report to the
king of France that blamed the heavens, in the form of a conjunction of three planets in 1345 that caused a "great pestilence in the air". This report became
the first and most widely circulated of a series of plague tracts that sought to give advice to sufferers. That the plague was caused by bad air became the most
widely accepted theory. Today, this is known as the Miasma theory. The word 'plague' had no special significance at this time, and only the recurrence of
outbreaks during the Middle Ages gave it the name that has become the medical term.
</item 41>

<item 42>
History of Europe
The Late Middle Ages spanned the 14th and early 15th centuries. Around 1300, centuries of European prosperity and growth came to a halt. A series of famines and
plagues, such as the Great Famine of 1315–1317 and the Black Death, killed people in a matter of days, reducing the population of some areas by half as many
survivors fled. Kishlansky reports:
</item 42>

<item 43>
Middle Ages
The Late Middle Ages was marked by difficulties and calamities including famine, plague, and war, which significantly diminished the population of Europe;
between 1347 and 1350, the Black Death killed about a third of Europeans. Controversy, heresy, and schism within the Church paralleled the interstate conflict,
civil strife, and peasant revolts that occurred in the kingdoms. Cultural and technological developments transformed European society, concluding the Late
Middle Ages and beginning the early modern period.
</item 43>

<item 44>
Marshall Plan
The Marshall Plan (officially the European Recovery Program, ERP) was an American initiative to aid Western Europe, in which the United States gave over $12
billion (nearly $100 billion in 2016 US dollars) in economic assistance to help rebuild Western European economies after the end of World War II. The plan was
in operation for four years beginning on April 3, 1948. The goals of the United States were to rebuild war - torn regions, remove trade barriers, modernize
industry, improve European prosperity, and prevent the spread of Communism. The Marshall Plan required a lessening of interstate barriers, a dropping of many
regulations, and encouraged an increase in productivity, trade union membership, as well as the adoption of modern business procedures.
</item 44>

<item 45>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 45>

<item 46>
Black Death
The Black Death, also known as the Great Plague, the Black Plague, or the Plague, was one of the most devastating pandemics in human history, resulting in the
deaths of an estimated 75 to 200 million people in Eurasia and peaking in Europe from 1347 to 1351. The bacterium Yersinia pestis, which results in several
forms of plague, is believed to have been the cause. The plague created a series of religious, social and economic upheavals, which had profound effects on the
course of European history.
</item 46>

<item 47>
Black Death
In addition to arguing that the rat population was insufficient to account for a bubonic plague pandemic, sceptics of the bubonic plague theory point out that
the symptoms of the Black Death are not unique (and arguably in some accounts may differ from bubonic plague); that transference via fleas in goods was likely
to be of marginal significance; and that the DNA results may be flawed and might not have been repeated elsewhere, despite extensive samples from other mass
graves. Other arguments include the lack of accounts of the death of rats before outbreaks of plague between the 14th and 17th centuries; temperatures that are
too cold in northern Europe for the survival of fleas; that, despite primitive transport systems, the spread of the Black Death was much faster than that of
modern bubonic plague; that mortality rates of the Black Death appear to be very high; that, while modern bubonic plague is largely endemic as a rural disease,
the Black Death indiscriminately struck urban and rural areas; and that the pattern of the Black Death, with major outbreaks in the same areas separated by 5 to
15 years, differs from modern bubonic plague—which often becomes endemic for decades with annual flare-ups.
</item 47>

<item 48>
Great Famine (Ireland)
The Great Famine (Irish: an Gorta Mór, (anɣ ˈgɔɾɣt̪ɣa mɣoːɾɣ)) or the Great Hunger was a period of mass starvation, disease, and emigration in Ireland between
1845 and 1849. It is sometimes referred to, mostly outside Ireland, as the Irish Potato Famine, because about two - fifths of the population was solely reliant
on this cheap crop for a number of historical reasons. During the famine, about one million people died and a million more emigrated from Ireland, causing the
island's population to fall by between 20% and 25%.
</item 48>

<item 49>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 49>

<item 50>
Black Death
The plague theory was first significantly challenged by the work of British bacteriologist J. F. D. Shrewsbury in 1970, who noted that the reported rates of
mortality in rural areas during the 14th-century pandemic were inconsistent with the modern bubonic plague, leading him to conclude that contemporary accounts
were exaggerations. In 1984 zoologist Graham Twigg produced the first major work to challenge the bubonic plague theory directly, and his doubts about the
identity of the Black Death have been taken up by a number of authors, including Samuel K. Cohn, Jr. (2002), David Herlihy (1997), and Susan Scott and
Christopher Duncan (2001).
</item 50>
=== END ITEM id=51b4b5570de1939c ===

=== ITEM id=b11d5955b801bef9 ===
Gold sentences and facts:
Sentence 0: In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
  Fact 0.0: In 1166, Stefan Nemanja overthrew Tihomir in a coup.
  Fact 0.1: Stefan Nemanja had Tihomir and Tihomir's brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168.
  Fact 0.2: Stefan Nemanja defeated Tihomir and Tihomir's Byzantine army.
  Fact 0.3: Tihomir drowned in a river.
  Fact 0.4: The other brothers of Tihomir were stripped of their titles.
  Fact 0.5: Stefan Nemanja became ruler of All Serbia.
  Fact 0.6: Stefan Nemanja pardoned the brothers of Tihomir.
  Fact 0.7: Stracimir continued to rule Stracimir's own lands.
  Fact 0.8: When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
Sentence 1: He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their war flags; the church is one of the largest church buildings in the world.
  Fact 1.0: Saint Sava is widely considered one of the most important figures of Serbian history.
  Fact 1.1: Saint Sava is venerated by the Serbian Orthodox Church as its founder.
  Fact 1.2: Many artistic works from the Middle Ages to modern times have interpreted Saint Sava's career.
  Fact 1.3: Saint Sava is the patron saint of Serbia, Serbs, and Serbian education.
  Fact 1.4: The Church of Saint Sava in Belgrade is dedicated to Saint Sava.
  Fact 1.5: The Church of Saint Sava in Belgrade was built where the Ottomans burnt Saint Sava's remains in 1594.
  Fact 1.6: The Ottomans burnt Saint Sava's remains during an uprising in which the Serbs used icons of Sava as their war flags.
  Fact 1.7: The Church of Saint Sava is one of the largest church buildings in the world.

Retrieved items:
<item 1>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 1>

<item 2>
Svatopluk II
Svatopluk II or Svätopluk II (Latin: "Zentobolchus") was a member of the House of Mojmír and Prince in Moravia (maybe of Nitra) from 894 to 899, as which he
strove to control all of Great Moravia.
</item 2>

<item 3>
Josip Broz Tito
In 1934 the Zagreb Provincial Committee sent Tito to Vienna where all the Central Committee of the Communist Party of Yugoslavia had sought refuge. He was
appointed to the Committee and started to appoint allies to him, among them Edvard Kardelj, Milovan Đilas, Aleksandar Ranković and Boris Kidrič. In 1935, Tito
travelled to the Soviet Union, working for a year in the Balkans section of Comintern. He was a member of the Soviet Communist Party and the Soviet secret
police (NKVD). Tito was also involved in recruiting for the Dimitrov Battalion, a group of volunteers serving in the Spanish Civil War. In 1936, the Comintern
sent "Comrade Walter" (i.e. Tito) back to Yugoslavia to purge the Communist Party there. In 1937, Stalin had the Secretary-General of the CPY, Milan Gorkić,
murdered in Moscow. Subsequently Tito was appointed Secretary-General of the still-outlawed CPY.
</item 3>

<item 4>
Kaributas
Kaributas was born some time after 1350 (exact date is unknown) to Algirdas of Lithuania and Uliana of Tver. Born a pagan, around 1380 he was baptised in the
Orthodox rite and became the prince of Severian Novgorod. He adopted the Christian name of Dmitry and hence is sometimes referred to as Dmitry Korybut (a
combination of his Slavicised Lithuanian name Kaributas and his Christian name). He appeared in politics during the Lithuanian Civil War (1381–1384) when he
supported his brother Jogaila against his uncle Kęstutis and cousin Vytautas. In 1382 he began a rebellion in Severian Novgorod, engaging Kęstutis' forces so
that Jogaila could attack and capture lightly guarded Vilnius, capital of the Grand Duchy. He also witnessed the Treaty of Dubysa with the Teutonic Knights.
</item 4>

<item 5>
Stracimir Zavidović
In 1166 Stefan Nemanja overthrew Tihomir in a coup and had him and his brothers, Stracimir and Miroslav, expelled to Byzantium in 1167/1168. Stefan Nemanja
defeated Tihomir and his Byzantine army. Tihomir drowned in a river and the other brothers were stripped of their titles, with Nemanja becoming ruler of All
Serbia. He pardoned his brothers and Stracimir continued to rule his lands. When Stefan Nemanja besieged and retook control of Duklja in the 1180s, Stracimir
and Miroslav attacked the forces of Doclean ruler and kinsman Mihailo.
</item 5>

<item 6>
Boris Tadić
Boris Tadić (, ; born 15 January 1958) is a Serbian politician who served as President of Serbia from 2004 to 2012. He was elected to his first term on 27 June
2004, when Serbia was part of Serbia and Montenegro, and re-elected for a second term on 3 February 2008, this time as president of independent Serbia. He
resigned on 5 April 2012 in order to trigger an early election. Prior to his presidency, Tadić served as the last Minister of Telecommunications of the Federal
Republic of Yugoslavia and as the first Minister of Defence of Serbia and Montenegro. He is a psychologist by profession.
</item 6>

<item 7>
Josip Broz Tito
On 6 April 1941, German forces, with Hungarian and Italian assistance, launched an invasion of Yugoslavia. On 10 April 1941, Slavko Kvaternik proclaimed the
Independent State of Croatia, and Tito responded by forming a Military Committee within the Central Committee of the Yugoslav Communist Party. Attacked from all
sides, the armed forces of the Kingdom of Yugoslavia quickly crumbled. On 17 April 1941, after King Peter II and other members of the government fled the
country, the remaining representatives of the government and military met with the German officials in Belgrade. They quickly agreed to end military resistance.
On 1 May 1941, Tito issued a pamphlet calling on the people to unite in a battle against the occupation. On 27 June 1941, the Central Committee of the Communist
Party of Yugoslavia appointed Tito Commander in Chief of all project national liberation military forces. On 1 July 1941, the Comintern sent precise
instructions calling for immediate action.
</item 7>

<item 8>
Josip Broz Tito
On 7 April 1963, the country changed its official name to the Socialist Federal Republic of Yugoslavia. Reforms encouraged private enterprise and greatly
relaxed restrictions on freedom of speech and religious expression. Tito subsequently went on a tour of the Americas. In Chile, two government ministers
resigned over his visit to that country. In the autumn of 1960 Tito met President Dwight D. Eisenhower at the United Nations General Assembly meeting. Tito and
Eisenhower discussed a range of issues from arms control to economic development. When Eisenhower remarked that Yugoslavia's neutralism was "neutral on his
side", Tito replied that neutralism did not imply passivity but meant "not taking sides".
</item 8>

<item 9>
Late Middle Ages
At the end of the 15th century the Ottoman Empire advanced all over Southeastern Europe, eventually conquering the Byzantine Empire and extending control over
the Balkan states. Hungary was the last bastion of the Latin Christian world in the East, and fought to keep its rule over a period of two centuries. After the
tragic death of the young king Vladislaus I of Hungary during the Battle of Varna in 1444 against the Ottomans, the Kingdom was placed in the hands of count
John Hunyadi, who became Hungary's regent-governor (1446–1453). Hunyadi was considered one of the most relevant military figures of the 15th century: Pope Pius
II awarded him the title of Athleta Christi or Champion of Christ for being the only hope of resisting the Ottomans from advancing to Central and Western
Europe.
</item 9>

<item 10>
Saint Sava
He is widely considered as one of the most important figures of Serbian history. Saint Sava is venerated by the Serbian Orthodox Church as its founder on . Many
artistic works from the Middle Ages to modern times have interpreted his career. He is the patron saint of Serbia, Serbs, and Serbian education. The Church of
Saint Sava in Belgrade is dedicated to him, built where the Ottomans burnt his remains in 1594 during an uprising in which the Serbs used icons of Sava as their
war flags; the church is one of the largest church buildings in the world.
</item 10>
=== END ITEM id=b11d5955b801bef9 ===
