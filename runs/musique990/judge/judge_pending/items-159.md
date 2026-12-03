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

=== ITEM id=30691ddb487633f2 ===
Gold sentences and facts:
Sentence 0: The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's Tale '',`` The Parson's Tale'', etc.).
  Fact 0.0: The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood.
  Fact 0.1: The Handmaid's Tale is set in a near-future New England.
  Fact 0.2: The Handmaid's Tale is set in a totalitarian, Christian theonomy that has overthrown the United States government.
  Fact 0.3: The Handmaid's Tale explores themes of women in subjugation.
  Fact 0.4: The Handmaid's Tale explores the various means by which women gain individualism and independence.
  Fact 0.5: The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales.
  Fact 0.6: The Canterbury Tales is a series of connected stories.
  Fact 0.7: The Canterbury Tales includes 'The Merchant's Tale'.
  Fact 0.8: The Canterbury Tales includes 'The Parson's Tale'.
Sentence 1: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 1.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 1.1: New England is slightly larger than the state of Washington.
  Fact 1.2: New England is larger than England.
  Fact 1.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 1.4: Maine is only the 39th-largest state.
  Fact 1.5: Maine is slightly smaller than Indiana.
  Fact 1.6: The remaining New England states are among the smallest in the U.S.
  Fact 1.7: Rhode Island is the smallest state.

Retrieved items:
<item 1>
List of municipalities in Georgia (U.S. state)
The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents.
The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied
for the smallest at 0.18 sq mi (0.47 km) each.
</item 1>

<item 2>
51st state
Such a state would have a population of 412,381 (slightly lower than Wyoming's population) and a land area of 911.82 square miles (2,361.6 km2) (slightly
smaller than Rhode Island). American Samoa could possibly be part of such a state, increasing the population to 467,900 and the area to 988.65 square miles
(2,560.6 km2). Radio Australia, in late May 2008, issued signs of Guam and the Northern Mariana Islands becoming one again and becoming the 51st state.
</item 2>

<item 3>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 3>

<item 4>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 4>

<item 5>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 5>

<item 6>
History of the Puritans in North America
By contrast, nearly half of the Puritan immigrants to the New World were women, and there was very little intermarriage with Indians. The majority of families
who traveled to Massachusetts Bay were families in progress, with parents who were not yet through with their reproductive years and whose continued fertility
made New England's population growth possible. The women who emigrated were critical agents in the success of the establishment and maintenance of the Puritan
colonies in North America. Success in the early colonial economy depended largely on labor, which was conducted by members of Puritan families.
</item 6>

<item 7>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 7>

<item 8>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 8>

<item 9>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 9>

<item 10>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel is based around the journey of the handmaid Offred, an emphasis on
the possessive form ``of Fred, ''as handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 10>

<item 11>
The Handmaid's Tale (TV series)
The Handmaid's Tale is an American television series created by Bruce Miller based on the 1985 novel of the same name by Canadian writer Margaret Atwood. It was
ordered by streaming service Hulu with a straight - to - series order of 10 episodes, with the production beginning in late 2016.
</item 11>

<item 12>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale, for which she was nominated for the Primetime Emmy Award for Outstanding Supporting Actress
in a Drama Series.
</item 12>

<item 13>
The Handmaid's Tale (TV series)
The Handmaid's Tale is an American web television series created by Bruce Miller, based on the 1985 novel of the same name by Margaret Atwood. It was ordered by
streaming service Hulu with a straight - to - series order of 10 episodes, with the production beginning in late 2016. The plot follows a dystopian future
following a Second American Civil War where women, called ``Handmaids '', are forced into sexual and child - bearing servitude.
</item 13>

<item 14>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 14>

<item 15>
Oklahoma
Oklahoma is part of a geographical region characterized by conservative and Evangelical Christianity known as the "Bible Belt". Spanning the southern and
eastern parts of the United States, the area is known for politically and socially conservative views, even though Oklahoma has more voters registered with the
Democratic Party than with any other party. Tulsa, the state's second largest city, home to Oral Roberts University, is sometimes called the "buckle of the
Bible Belt". According to the Pew Research Center, the majority of Oklahoma's religious adherents – 85 percent – are Christian, accounting for about 80 percent
of the population. The percentage of Oklahomans affiliated with Catholicism is half of the national average, while the percentage affiliated with Evangelical
Protestantism is more than twice the national average – tied with Arkansas for the largest percentage of any state.
</item 15>

<item 16>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 16>

<item 17>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America, is a federal republic composed of 50 states, a federal district, five
major self - governing territories, and various possessions. At 3.8 million square miles (9.8 million km) and with over 325 million people, the United States is
the world's third - or fourth - largest country by total area and the third-most populous. The capital is Washington, D.C., and the largest city by population
is New York City. Forty - eight states and the capital's federal district are contiguous and located in North America between Canada and Mexico. The state of
Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait from Russia to the west. The state of Hawaii is
an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the Caribbean Sea, stretching across nine official time
zones. The extremely diverse geography, climate, and wildlife of the United States make it one of the world's 17 megadiverse countries.
</item 17>

<item 18>
Mother Country: Britain, the Welfare State, and Nuclear Pollution
Mother Country: Britain, the Welfare State, and Nuclear Pollution (1989) is a work of nonfiction by Marilynne Robinson that tells the story of Sellafield, a
government nuclear reprocessing plant located on the coast of the Irish Sea. The book shows how the closest village to Sellafield suffers from death and disease
due to decades of waste and radiation from the plant. "Mother Country" was a National Book Award finalist for Nonfiction in 1989. While on sabbatical in
England, Robinson's interest in the environmental ramifications of the plant began when she discovered a newspaper article detailing its hazards.
</item 18>

<item 19>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states - Maine, Kentucky, Vermont, and West Virginia - have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 19>

<item 20>
The Handmaid's Tale
The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that
has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and
independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's
Tale '',`` The Parson's Tale'', etc.).
</item 20>

<item 21>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 21>

<item 22>
List of extreme points of the United States
Utqiaġvik, Alaska 71 ° 17 ′ 44 ''N 156 ° 45 ′ 59'' W ﻿ / ﻿ 71.29556 ° N 156.76639 ° W ﻿ / 71.29556; - 156.76639 ﻿ (Barrow) -- northernmost incorporated place in
all U.S. territory, population about 4,000
</item 22>

<item 23>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 23>

<item 24>
History of the Puritans in North America
The Great Migration of Puritans to New England was primarily an exodus of families. Between 1630 and 1640, over 13,000 men, women, and children sailed to
Massachusetts. The religious and political factors behind the Great Migration influenced the demographics of the emigrants. Groups of young men seeking economic
success predominated the Virginia colonies, whereas Puritan ships were laden with ``ordinary ''people, old and young, families as well as individuals. Just a
quarter of the emigrants were in their twenties when they boarded ship in the 1630s, making young adults a minority in New England settlements. The New World
Puritan population was more of a cross section in age of English population than those of other colonies. This meant that the Massachusetts Bay Colony retained
a relatively normal population composition. In the colony of Virginia, the ratio of colonist men to women was 4: 1 in early decades and at least 2: 1 in later
decades, and only limited intermarriage took place with Indian women.
</item 24>

<item 25>
Maine
Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180
m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R)
President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins
(R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me.
Website www.maine.gov
</item 25>

<item 26>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 26>

<item 27>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 27>

<item 28>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale. She was nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series for the latter role.
</item 28>

<item 29>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 29>

<item 30>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 30>

<item 31>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 31>

<item 32>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states -- Maine, Kentucky, Vermont, and West Virginia -- have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 32>

<item 33>
New York City
The New York metropolitan area is home to a self-identifying gay and bisexual community estimated at 568,903 individuals, the largest in the United States and
one of the world's largest. Same-sex marriages in New York were legalized on June 24, 2011 and were authorized to take place beginning 30 days thereafter.
</item 33>

<item 34>
Maine
State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide
'', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital
Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)%
water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.)
</item 34>

<item 35>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 35>

<item 36>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 36>

<item 37>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White Oak Pictures MGM Television Hulu Originals Release
Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 37>

<item 38>
New England
The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger
than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana.
The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
</item 38>

<item 39>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America (/ əˈmɛrɪkə /), is a federal republic composed of 50 states, a federal
district, five major self - governing territories, and various possessions. Forty - eight states and the federal district are contiguous and located in North
America between Canada and Mexico. The state of Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait
from Russia to the west. The state of Hawaii is an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the
Caribbean Sea, stretching across nine official time zones. The extremely diverse geography, climate and wildlife of the United States make it one of the world's
17 megadiverse countries.
</item 39>

<item 40>
New York (state)
New York covers 54,555 square miles (141,300 km) and ranks as the 27th largest state by size. The highest elevation in New York is Mount Marcy in the
Adirondacks, at 5,344 feet (1,629 meters) above sea level; while the state's lowest point is at sea level, on the Atlantic Ocean.
</item 40>

<item 41>
Boston
Boston (pronounced i/ˈbɒstən/) is the capital and largest city of the Commonwealth of Massachusetts in the United States. Boston also served as the historic
county seat of Suffolk County until Massachusetts disbanded county government in 1999. The city proper covers 48 square miles (124 km2) with an estimated
population of 655,884 in 2014, making it the largest city in New England and the 24th largest city in the United States. The city is the economic and cultural
anchor of a substantially larger metropolitan area called Greater Boston, home to 4.7 million people and the tenth-largest metropolitan statistical area in the
country. Greater Boston as a commuting region is home to 8.1 million people, making it the sixth-largest combined statistical area in the United States.
</item 41>

<item 42>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 42>

<item 43>
51st state
The phrase "51st state" can be used in a positive sense, meaning that a region or territory is so aligned, supportive, and conducive with the United States,
that it is like a U.S. state. It can also be used in a pejorative sense, meaning an area or region is perceived to be under excessive American cultural or
military influence or control. In various countries around the world, people who believe their local or national culture has become too Americanized sometimes
use the term "51st state" in reference to their own countries.
</item 43>

<item 44>
New York City
The City of New York, often called New York City (NYC) or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous megacities, with an estimated 20,320,876 people in its 2017 Metropolitan Statistical Area and 23,876,155
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 44>

<item 45>
New York City
The City of New York, often called New York City or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous metacities, with an estimated 20.3 million people in its 2017 Metropolitan Statistical Area and 23.7 million
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 45>

<item 46>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 46>

<item 47>
Climate of the United States
The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th
meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the
climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is
tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The
West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is
largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
</item 47>

<item 48>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood, originally published in 1985. It is set in a near - future New England, in a
totalitarian state resembling a theonomy, which has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name
derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 48>

<item 49>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 49>

<item 50>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 50>
=== END ITEM id=30691ddb487633f2 ===

=== ITEM id=8d80067dfe563898 ===
Gold sentences and facts:
Sentence 0: Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
  Fact 0.0: Lostock Dam is a minor rockfill and clay core embankment dam.
  Fact 0.1: Lostock Dam has a concrete lined, flip bucket spillway across the Paterson River.
  Fact 0.2: Lostock Dam is located upstream of the village of East Gresford.
  Fact 0.3: Lostock Dam is in the Hunter region of New South Wales, Australia.
  Fact 0.4: The purpose of Lostock Dam includes flood mitigation.
  Fact 0.5: The purpose of Lostock Dam includes irrigation.
  Fact 0.6: The purpose of Lostock Dam includes water supply.
  Fact 0.7: The purpose of Lostock Dam includes conservation.
  Fact 0.8: Mini hydro-power facilities were retrofitted to Lostock Dam in 2010.
  Fact 0.9: The impounded reservoir is also called Lostock Dam.
Sentence 1: Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales, Australia.
  Fact 1.0: Paterson River is a perennial river.
  Fact 1.1: Paterson River is part of the Hunter River catchment.
  Fact 1.2: Paterson River is located in the Hunter and Mid North Coast regions of New South Wales, Australia.

Retrieved items:
<item 1>
Lostock Dam
Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of
East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini
hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
</item 1>

<item 2>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 2>

<item 3>
Loimijoki
The river Loimijoki is a river in Finland and the longest tributary of the river Kokemäenjoki. The river originates at the lake Pyhäjärvi in Tammela and joins
the river Kokemäenjoki in Huittinen. There is a difference in elevation between the source and the mouth of the river, which is long. The river drains a
catchment area of . The river has several dams at Forssa, Jokioinen and Loimaa.
</item 3>

<item 4>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 4>

<item 5>
Graph query row:
watercourse: Paterson River
relationship: PART_OF
connected_to: Hunter River catchment
</item 5>

<item 6>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 6>

<item 7>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 7>

<item 8>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 8>

<item 9>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 9>

<item 10>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 10>
=== END ITEM id=8d80067dfe563898 ===

=== ITEM id=4c6c4d80aa9c7c9e ===
Gold sentences and facts:
Sentence 0: Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent one season as Bromsgrove's assistant manager.
  Fact 0.0: Foster was born in South Yardley, Birmingham.
  Fact 0.1: Foster joined Birmingham City as a junior.
  Fact 0.2: Foster made his first team debut for Birmingham City at the age of 19 as a full back.
  Fact 0.3: For the next three seasons, Foster played occasionally for Birmingham City's first team.
  Fact 0.4: During those seasons, Foster played either at full back or as Trevor Smith's deputy at centre-half.
  Fact 0.5: Foster's most notable such appearance was in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma.
  Fact 0.6: Trevor Smith sustained an injury that resulted in him leaving Birmingham City.
  Fact 0.7: Foster took over at centre half after Trevor Smith's injury.
  Fact 0.8: Foster kept his place at centre half for another couple of seasons.
  Fact 0.9: Foster was used less frequently in his last two years at Birmingham City.
  Fact 0.10: Foster spent three months on loan at Crewe Alexandra.
  Fact 0.11: Foster made a permanent move to Plymouth Argyle, where he ended his Football League career.
  Fact 0.12: Foster went on to play for Chelmsford City.
  Fact 0.13: Foster went on to play for Bromsgrove Rovers.
  Fact 0.14: Foster spent one season as Bromsgrove Rovers' assistant manager.
Sentence 1: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 1.0: The Trophy was stolen from a display in the shop window of W. Shillcock, a football fitter, in Newton Row, Birmingham.
  Fact 1.1: The Trophy was stolen after the Final.
  Fact 1.2: The Trophy was never recovered, despite a £10 reward.
  Fact 1.3: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning.
  Fact 1.4: Cash was taken from a drawer along with the Trophy.
  Fact 1.5: The cup was replaced by a copy of the original.
  Fact 1.6: The copy was made by Howard Vaughton.
  Fact 1.7: Howard Vaughton is a former Aston Villa player.
  Fact 1.8: Howard Vaughton is an England international.
  Fact 1.9: Howard Vaughton opened a silversmith's business after his retirement from the game.
Sentence 2: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 2.0: On 5 November 1887 at Wellington Road, home team Aston Villa had a score of 4-0 in the FA Cup 2nd Round.
  Fact 2.1: On 23 March 1901 at Muntz Street, home team Small Heath had a score of 0-0 in the FA Cup Quarter Final.
  Fact 2.2: On 27 March 1901 at Villa Park, home team Aston Villa had a score of 1-0 in the FA Cup Quarter Final replay.
  Fact 2.3: On 23 May 1963 at St Andrew's, home team Birmingham City had a score of 3-1 in the League Cup Final 1st leg, with attendance 31,850.
  Fact 2.4: On 27 May 1963 at Villa Park, home team Aston Villa had a score of 0-0 in the League Cup Final 2nd leg, with attendance 37,921.
  Fact 2.5: On 27 September 1988 at St Andrew's, home team Birmingham City had a score of 0-2 in the League Cup 2nd Round 1st leg.
  Fact 2.6: On 12 October 1988 at Villa Park, home team Aston Villa had a score of 5-0 in the League Cup 2nd Round 2nd leg.
  Fact 2.7: On 9 November 1988 at Villa Park, home team Aston Villa had a score of 6-0 in the Full Members Cup 1st Round, with attendance 8,324.
  Fact 2.8: On 21 September 1993 at St Andrew's, home team Birmingham City had a score of 0-1 in the League Cup 2nd Round 1st leg, with attendance 27,815.
  Fact 2.9: On 6 October 1993 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 2nd Round 2nd leg, with attendance 35,856.
  Fact 2.10: On 1 December 2010 at St Andrew's, home team Birmingham City had a score of 2-1 in the League Cup Quarter Final, with attendance 27,679.
  Fact 2.11: On 22 September 2015 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 3rd Round, with attendance 34,442.

Retrieved items:
<item 1>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 1>

<item 2>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 2>

<item 3>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 3>

<item 4>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 4>

<item 5>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 5>

<item 6>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 6>

<item 7>
Newcastle United F.C.
The club found it difficult to adjust to the Second Division and were nearly further relegated in the 1937 -- 38 season, when they were spared on goal averages.
However, when World War II broke in 1939, Newcastle had a chance to regroup, and in the War period, they brought in Jackie Milburn, Tommy Walker and Bobby
Cowell. They were finally promoted back to the First Division at the end of the 1947 -- 48 season. During the 1950s, Newcastle won the FA Cup trophy on three
occasions within a five - year period, beating Blackpool in 1951, Arsenal in 1952, and Manchester City in 1955. However, after this last FA Cup victory the club
fell back into decline and were relegated to the Second Division once again at the end of the 1960 -- 61 season under the management of Charlie Mitten. Mitten
left after one season in the Second Division and was replaced by former player Joe Harvey. Newcastle returned to the First Division at the end of the 1964 -- 65
season after winning the Second Division title.
</item 7>

<item 8>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 8>

<item 9>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 9>

<item 10>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 10>
=== END ITEM id=4c6c4d80aa9c7c9e ===

=== ITEM id=64f8e9a3da0a7cba ===
Gold sentences and facts:
Sentence 0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 0.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 0.1: The Cleveland Indians compete in Major League Baseball (MLB).
  Fact 0.2: The Cleveland Indians are a member club of the American League (AL) Central division.
  Fact 0.3: The Cleveland Indians have played at Progressive Field since a date omitted from the sentence.
  Fact 0.4: The Cleveland Indians' spring training facility is at Goodyear Ballpark.
  Fact 0.5: Goodyear Ballpark is in Goodyear, Arizona.
  Fact 0.6: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won two World Series championships.
  Fact 0.7: The Cleveland Indians won World Series championships in 1920 and 1948.
  Fact 0.8: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won 10 Central Division titles.
  Fact 0.9: Since their establishment as a major league franchise in 1901, the Cleveland Indians have won six American League pennants.
  Fact 0.10: The Cleveland Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
Sentence 1: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
  Fact 1.0: Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle, Reggie Jackson, Harmon Killebrew, Ernie Banks, Mike Schmidt, Dave Kingman, Sammy Sosa, Ken Griffey, Jr., and Eddie Mathews.
  Fact 1.1: Mickey Mantle mythically hit 'the longest home run ever' on September 10, 1960.
  Fact 1.2: Mickey Mantle's mythical home run was at an estimated distance of 643 feet (196 m).
  Fact 1.3: The 643-foot distance for Mickey Mantle's home run was measured after the ball stopped rolling.
  Fact 1.4: Sammy Sosa hit 60 or more home runs in a season 3 times.
  Fact 1.5: In 1987, Joey Meyer of the Denver Zephyrs hit the longest verifiable home run in professional baseball history.
  Fact 1.6: Joey Meyer's home run was measured at a distance of 582 feet (177 m).
  Fact 1.7: Joey Meyer's home run was hit inside Denver's Mile High Stadium.
  Fact 1.8: Major League Baseball's longest verifiable home run distance is about 575 feet (175 m).
  Fact 1.9: Babe Ruth hit the home run measured at about 575 feet (175 m).
  Fact 1.10: Babe Ruth's 575-foot home run was hit to straightaway center field at Tiger Stadium.
  Fact 1.11: Tiger Stadium was then called Navin Field and was before the double-deck.
  Fact 1.12: Babe Ruth's 575-foot home run landed nearly across the intersection of Trumbull and Cherry.
Sentence 2: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 2.0: Wilson was released by the Cleveland Indians following the 1986 season.
  Fact 2.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners.
  Fact 2.2: Wilson signed with the Seattle Mariners on March 1, 1988.
  Fact 2.3: Wilson played five games for the Seattle Mariners in the 1989 season.

Retrieved items:
<item 1>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 1>

<item 2>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 2>

<item 3>
Graph query row:
person: Jim Wilson
relationship: WORKS_FOR
related: Seattle Mariners
</item 3>

<item 4>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (626), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 4>

<item 5>
List of Major League Baseball career home run leaders
Barry Bonds holds the Major League Baseball home run record with 762. He passed Hank Aaron, who is currently second with 755, on August 7, 2007. The only other
player to have hit 700 or more is Babe Ruth with 714. Alex Rodriguez (696), Willie Mays (660), Ken Griffey, Jr. (630), Albert Pujols (613), Jim Thome (612), and
Sammy Sosa (609) are the only other players to have hit 600 or more.
</item 5>

<item 6>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 6>

<item 7>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 7>

<item 8>
50 home run club
In Major League Baseball (MLB), the 50 home run club is the group of batters who have hit 50 or more home runs in a single season. Babe Ruth was the first to
achieve this, doing so in 1920. By reaching the milestone, he also became the first player to hit 30 and then 40 home runs in a single - season, breaking his
own record of 29 from the 1919 season. Ruth subsequently became the first player to reach the 50 home run club on four occasions, repeating the achievement in
1921, 1927 and 1928. He remained the only player to accomplish this until Mark McGwire and Sammy Sosa matched his feat in 1999 and 2001, respectively, thus
becoming the only players to achieve four consecutive 50 home run seasons. Barry Bonds hit the most home runs to join the club, collecting 73 in 2001. The most
recent player to reach the milestone is Giancarlo Stanton.
</item 8>

<item 9>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 9>

<item 10>
Chicago Cubs
On October 1, 1932, in game three of the World Series between the Cubs and the New York Yankees, Babe Ruth allegedly stepped to the plate, pointed his finger to
Wrigley Field's center field bleachers and hit a long home run to center. There is speculation as to whether the "facts" surrounding the story are true or not,
but nevertheless Ruth did help the Yankees secure a World Series win that year and the home run accounted for his 15th and last home run in the post season
before he retired in 1935.
</item 10>
=== END ITEM id=64f8e9a3da0a7cba ===

=== ITEM id=c807716af1da3171 ===
Gold sentences and facts:
Sentence 0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 0.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 0.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 0.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 0.3: Minneapolis is abundantly rich in water.
  Fact 0.4: Minneapolis has 13 lakes.
  Fact 0.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 0.6: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 0.7: Many of Minneapolis's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 0.8: Minneapolis was once the world's flour milling capital.
  Fact 0.9: Minneapolis was once a hub for timber.
  Fact 0.10: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 0.11: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 0.12: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 0.13: Minneapolis is an integral link to the global economy.
  Fact 0.14: Minneapolis is categorized as a global city.
Sentence 1: Charles Andrew Bothwell (born December 13, 1981), known by his stage name 'Astronautalis', is an American alternative hip hop artist currently based in Minneapolis, Minnesota.
  Fact 1.0: Charles Andrew Bothwell was born December 13, 1981.
  Fact 1.1: Charles Andrew Bothwell is known by his stage name 'Astronautalis'.
  Fact 1.2: Astronautalis is an American alternative hip hop artist.
  Fact 1.3: Astronautalis is currently based in Minneapolis, Minnesota.
Sentence 2: In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States, without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
  Fact 2.0: In the Treaty of Paris after the Revolution, the British ceded the lands between the Appalachian Mountains and the Mississippi River to the United States.
  Fact 2.1: The British ceded those lands without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there.
  Fact 2.2: Many of the tribes had fought as allies of the British.
  Fact 2.3: The United States compelled tribal leaders to sign away lands in postwar treaties.
  Fact 2.4: The United States began dividing these lands for settlement.
  Fact 2.5: This provoked a war in the Northwest Territory in which the U.S. forces performed poorly.
  Fact 2.6: The Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians.
  Fact 2.7: President Washington dispatched a newly trained army to the region.
  Fact 2.8: The newly trained army decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.

Retrieved items:
<item 1>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 1>

<item 2>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 2>

<item 3>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 3>

<item 4>
Astronautalis
Charles Andrew Bothwell (born December 13, 1981), known by his stage name 'Astronautalis', is an American alternative hip hop artist currently based in
Minneapolis, Minnesota.
</item 4>

<item 5>
Louisiana Purchase
A dispute soon arose between Spain and the United States regarding the extent of Louisiana. The territory's boundaries had not been defined in the 1762 Treaty
of Fontainebleau that ceded it from France to Spain, nor in the 1801 Third Treaty of San Ildefonso ceding it back to France, nor the 1803 Louisiana Purchase
agreement ceding it to the United States.
</item 5>

<item 6>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 6>

<item 7>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 7>

<item 8>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 8>

<item 9>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 9>

<item 10>
Confederate Arizona
Confederate Arizona, commonly referred to as Arizona Territory, and officially the Territory of Arizona, was a territory claimed by the Confederate States of
America during the American Civil War, between 1861 and 1865. Delegates to secession conventions had voted in March 1861 to secede from the New Mexico Territory
and the United States, and seek to join the Confederacy. It consisted of the portion of the New Mexico Territory south of the 34th parallel, including parts of
the modern states of New Mexico and Arizona. Its capital was Mesilla along the southern border. The Confederate territory overlapped the Arizona Territory later
established by the Union government in 1863.
</item 10>
=== END ITEM id=c807716af1da3171 ===

=== ITEM id=4fc4209610bd9f93 ===
Gold sentences and facts:
Sentence 0: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 0.0: The Right Stuff Records is a reissue record label.
  Fact 0.1: The Right Stuff Records was part of EMI.
  Fact 0.2: EMI is now owned by Universal Music Group.
  Fact 0.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 1: MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
  Fact 1.0: MCA Records was an American record label owned by MCA Inc.
  Fact 1.1: MCA Inc. later gave way to the larger MCA Music Entertainment Group.
  Fact 1.2: MCA Music Entertainment Group is now Universal Music Group.
  Fact 1.3: MCA Records was part of MCA Music Entertainment Group until its dissolution in 2003.
  Fact 1.4: MCA Records' country division is MCA Nashville.
  Fact 1.5: MCA Nashville is a still active imprint of Universal Music Group Nashville.
Sentence 2: MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a near-absence of promotion for both records.
  Fact 2.0: MCA Records picked up the reissue rights for 'Con-Test' in 1986.
  Fact 2.1: MCA Records picked up the reissue rights for Nash's 'American Band-ages' in 1986.
  Fact 2.2: The abrupt change in record labels led to a near-absence of promotion for both records.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: The party of Gaspar de Portolà camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769.
  Fact 3.4: There are two different versions of the naming of the city.
  Fact 3.5: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.6: The feast day of Saint Monica is actually May 4.
  Fact 3.7: Another version says the city was named by Juan Crespí on account of a pair of springs.
  Fact 3.8: The pair of springs, the Kuruvungna Springs (Serra Springs), were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 1>

<item 2>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 2>

<item 3>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 3>

<item 4>
Kontor Records
Kontor Records is a record label based in Hamburg, Germany. The label's artist roster includes ATB, Tiësto and Scooter. Jens Thele is the head manager of Kontor
and is also the manager of Scooter.
</item 4>

<item 5>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 5>

<item 6>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 6>

<item 7>
Con-Test
MCA Records picked up the reissue rights for "Con-Test", as well as Nash's "American Band-ages" in 1986, but the abrupt change in record labels led to a
near-absence of promotion for both records.
</item 7>

<item 8>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 8>

<item 9>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 9>

<item 10>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 10>
=== END ITEM id=4fc4209610bd9f93 ===
