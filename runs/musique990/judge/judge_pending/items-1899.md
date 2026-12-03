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

=== ITEM id=2daf49d52560b37d ===
Gold sentences and facts:
Sentence 0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 0.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 0.1: The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 0.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 0.3: The settlement's first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 0.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 0.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 0.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 0.7: By 1832, the town renamed itself Springfield, after Springfield, Massachusetts.
  Fact 0.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 0.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 0.10: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 0.11: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 0.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 0.13: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 0.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 0.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 0.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 0.17: Abraham Lincoln's associates were nicknamed the 'Long Nine'.
  Fact 0.18: The Long Nine had a combined height of 54 feet (16 m).
Sentence 1: The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount Pictures.
  Fact 1.0: The Poor Boob is a lost 1919 American silent comedy film.
  Fact 1.1: The Poor Boob was directed by Donald Crisp.
  Fact 1.2: The Poor Boob was written by Margaret Mayo, Z. Wall Covington and Gardner Hunting.
  Fact 1.3: The Poor Boob stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins.
  Fact 1.4: The Poor Boob was released on March 9, 1919, by Paramount Pictures.
Sentence 2: Superior Drilling Company was a manufacturer of farming implements that formed in the late 1800' to 1903 in Springfield, Ohio, United States.
  Fact 2.0: Superior Drilling Company was a manufacturer of farming implements.
  Fact 2.1: Superior Drilling Company formed in Springfield, Ohio, United States, between the late 1800s and 1903.
Sentence 3: Margaret Mayo, born Lillian Elizabeth Slatten (November 19, 1882 in Brownsville, Illinois – February 25, 1951), was an American actress, playwright and screenwriter.
  Fact 3.0: Margaret Mayo was born Lillian Elizabeth Slatten.
  Fact 3.1: Margaret Mayo was born on November 19, 1882, in Brownsville, Illinois.
  Fact 3.2: Margaret Mayo died on February 25, 1951.
  Fact 3.3: Margaret Mayo was an American actress.
  Fact 3.4: Margaret Mayo was an American playwright.
  Fact 3.5: Margaret Mayo was an American screenwriter.

Retrieved items:
<item 1>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 1>

<item 2>
West Mineral, Kansas
West Mineral is a city in Cherokee County, Kansas, United States. It is the home of Big Brutus, the second largest electric shovel in the world. As of the 2010
census, the city population was 185.
</item 2>

<item 3>
The Poor Boob
The Poor Boob is a lost 1919 American silent comedy film directed by Donald Crisp and written by Margaret Mayo, Z. Wall Covington and Gardner Hunting. The film
stars Bryant Washburn, Wanda Hawley, Richard Rosson, Theodore Roberts, Raymond Hatton, and Jay Dwiggins. The film was released on March 9, 1919, by Paramount
Pictures.
</item 3>

<item 4>
Superior Drill Company
Superior Drilling Company was a manufacturer of farming implements that formed in the late 1800' to 1903 in Springfield, Ohio, United States.
</item 4>

<item 5>
Captain America: The Winter Soldier
Principal photography began on April 1, 2013, at the Raleigh Manhattan Beach Studios in Los Angeles, under the working title Freezer Burn. Scenes taking place
on the Lemurian Star were filmed on the Sea Launch Commander, docked in Long Beach, California. In early May, Dominic Cooper confirmed he would return as Howard
Stark. On May 14, 2013, production moved to Washington, D.C. with filming taking place at the National Mall and the Theodore Roosevelt Bridge. The following
day, Garry Shandling was spotted on set reprising his Iron Man 2 role of Senator Stern. Other filming locations in Washington, D.C. included the Willard Hotel
and Dupont Circle.
</item 5>

<item 6>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 6>

<item 7>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 7>

<item 8>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 8>

<item 9>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 9>

<item 10>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 10>

<item 11>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 11>

<item 12>
William B. Broydrick
William B. Broydrick (born October 30, 1948 in Boston, Massachusetts), was a member of the Wisconsin State Assembly, serving in the 16th Assembly District. He
graduated from Cornell University with a B.A. in Government in 1970 and attended Johns Hopkins University 1970-1971. Broydrick is married with one child.
</item 12>

<item 13>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 13>

<item 14>
Mr. Smith Goes to Washington
The governor of an unnamed western state, Hubert ``Happy ''Hopper (Guy Kibbee), has to pick a replacement for recently deceased U.S. Senator Sam Foley. His
corrupt political boss, Jim Taylor (Edward Arnold), pressures Hopper to choose his handpicked stooge, while popular committees want a reformer, Henry Hill. The
governor's children want him to select Jefferson Smith (James Stewart), the head of the Boy Rangers. Unable to make up his mind between Taylor's stooge and the
reformer, Hopper decides to flip a coin. When it lands on edge -- and next to a newspaper story on one of Smith's accomplishments -- he chooses Smith,
calculating that his wholesome image will please the people while his naïveté will make him easy to manipulate.
</item 14>

<item 15>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 15>

<item 16>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 16>

<item 17>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 17>

<item 18>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 18>

<item 19>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 19>

<item 20>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 20>
=== END ITEM id=2daf49d52560b37d ===

=== ITEM id=88428cf856d36972 ===
Gold sentences and facts:
Sentence 0: Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to date.
  Fact 0.0: Infest is the second studio album of the American rock band Papa Roach.
  Fact 0.1: Infest is the major-label debut of Papa Roach.
  Fact 0.2: Infest was released on April 25, 2000 through DreamWorks Records.
  Fact 0.3: Infest became the 20th highest-selling album of 2000 in the United States.
  Fact 0.4: The sound of Infest is nu metal and rap metal.
  Fact 0.5: Many of the songs on Infest contain rapping and hip hop influences.
  Fact 0.6: Infest was certified 3× Platinum in the U.S. on July 18, 2001.
  Fact 0.7: Infest peaked at 5 on the Billboard 200 chart.
  Fact 0.8: Infest earned Papa Roach a Grammy nomination for Best New Artist.
  Fact 0.9: Infest has sold more than seven million copies worldwide.
  Fact 0.10: Infest has sold three million copies in the U.S.
  Fact 0.11: Infest is Papa Roach's best-selling album to date.
Sentence 1: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 1.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 1.1: Papa Roach was formed in 1993.
  Fact 1.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 1.3: The original lineup of Papa Roach consisted of guitarist Jerry Horton.
  Fact 1.4: The original lineup of Papa Roach consisted of drummer Dave Buckner.
  Fact 1.5: The original lineup of Papa Roach consisted of bassist Will James.
  Fact 1.6: The original lineup of Papa Roach consisted of trombonist Ben Luther.
Sentence 2: Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
  Fact 2.0: Tamara Leitner was born on July 3, 1972 in San Diego, California.
  Fact 2.1: Tamara Leitner is an investigative TV reporter.
  Fact 2.2: Tamara Leitner is a former reality television contestant.
Sentence 3: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 3.0: San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 3.1: San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 3.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 3.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 3.4: The urban area of San Diego is the third-largest urban area in California, after the Los Angeles and San Francisco metropolitan areas.
  Fact 3.5: The Los Angeles metropolitan area, the San Francisco metropolitan area and the Riverside–San Bernardino area form the metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 3.6: The metropolitan areas in California larger than the San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.

Retrieved items:
<item 1>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 1>

<item 2>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 2>

<item 3>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 3>

<item 4>
Tammy Leitner
Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
</item 4>

<item 5>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 5>

<item 6>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 6>

<item 7>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 7>

<item 8>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 8>

<item 9>
Papa Roach
Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry
Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
</item 9>

<item 10>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 10>
=== END ITEM id=88428cf856d36972 ===

=== ITEM id=109e155deab7b6c7 ===
Gold sentences and facts:
Sentence 0: When the Winter War broke out the Finnish Navy moved to occupy the de-militarized Åland Islands and to protect merchant shipping. In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto. At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage. Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed. In December 1939 the ice became so thick that only the ice-breakers could still move. The two coastal defence ships were moved to the harbour in Turku where they were used to strengthen the air-defences of the city. They remained there for the rest of the war.
  Fact 0.0: When the Winter War broke out, the Finnish Navy moved to occupy the de-militarized Åland Islands.
  Fact 0.1: When the Winter War broke out, the Finnish Navy moved to protect merchant shipping.
  Fact 0.2: In the first month of the war, battles between Soviet ships and Finnish coastal batteries were fought at Hanko, Finland, Utö and Koivisto.
  Fact 0.3: At Koivisto and Hanko, the batteries forced Soviet battleships to retire with damage.
  Fact 0.4: Finnish efforts to use submarines ("Vesikko" and "Saukko") to sink Soviet capital ships failed.
  Fact 0.5: In December 1939 the ice became so thick that only the ice-breakers could still move.
  Fact 0.6: The two coastal defence ships were moved to the harbour in Turku.
  Fact 0.7: The two coastal defence ships were used to strengthen the air-defences of Turku.
  Fact 0.8: The two coastal defence ships remained in Turku for the rest of the war.
Sentence 1: The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five vessels.
  Fact 1.0: The R-class patrol boats were a class of Finnish patrol boats, originally constructed as coastal minesweepers.
  Fact 1.1: The R-class boats were modified into patrol boats by the end of the 1960s.
  Fact 1.2: The R-class boats were transferred to the Patrol Flotilla and later to the 7th Missile Flotilla.
  Fact 1.3: The R-class boats were used for sea patrol and as anti-submarine warfare vessels.
  Fact 1.4: The R-class boats were stricken from the Finnish Navy list in the 1990s.
  Fact 1.5: The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger.
  Fact 1.6: The three later vessels are sometimes referred to as the Rihtniemi and "Ruissalo" classes.
  Fact 1.7: The Finnish Navy used the designation R class for all five vessels.

Retrieved items:
<item 1>
PT boat
A PT boat (short for Patrol Torpedo boat) was a torpedo - armed fast attack craft used by the United States Navy in World War II. It was small, fast, and
inexpensive to build, valued for its maneuverability and speed but hampered at the beginning of the war by ineffective torpedoes, limited armament, and
comparatively fragile construction that limited some of the variants to coastal waters.
</item 1>

<item 2>
USS Dour (AM-223)
USS "Dour" (AM-223) was an built for the United States Navy during World War II. She was awarded three battle stars for service in the Pacific during World War
II. She was decommissioned in March 1947 and placed in reserve. While she remained in reserve, "Dour" was reclassified as MSF-223 in February 1955 but never
reactivated. In October 1962, she was sold to the Mexican Navy and renamed ARM "DM-16". She was stricken from Mexican Navy service in 1986, but her ultimate
fate is not reported in secondary sources.
</item 2>

<item 3>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 3>

<item 4>
HMS Leeds Castle (P258)
HMS "Leeds Castle" (P258) was a Castle-class patrol ship built by Hall, Russell & Company of Aberdeen, Scotland for the Royal Navy. She was launched in October
1980 and commissioned the following August. She was involved in the 1982 Falklands War, operating between the British territories of Ascension Island, South
Georgia, and the Falkland Islands as a dispatch vessel commanded by Lieutenant-Commander Colin Hamilton.
</item 4>

<item 5>
HMS Laforey (G99)
HMS "Laforey" was a L-class destroyer of the Royal Navy. She was commissioned in and served during the Second World War, and was torpedoed and sunk by a U-boat
in 1944. She had been adopted by the civil community of Northampton in November 1941.
</item 5>

<item 6>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 6>

<item 7>
HMAS Vendetta (D08)
HMAS "Vendetta" was one of three "Daring" class destroyers built for and operated by the Royal Australian Navy (RAN). The destroyer was built by Williamstown
Naval Dockyard and entered service in 1958. During her early career, "Vendetta" was deployed to the Far East Strategic Reserve on multiple occasions. In 1965
and 1966, the destroyer undertook deterrence patrols during the Indonesia-Malaysia Confrontation. Along with several runs escorting the troop transport to
Vietnam, from late 1969 to early 1970 "Vendetta" was assigned to combat operations, and became the only Australian-built warship to serve in a shore bombardment
role during the Vietnam War.
</item 7>

<item 8>
R-class patrol boat
The R-class patrol boats was a class of Finnish patrol boats, originally constructed as coastal minesweepers. They were modified into patrol boats by the end of
the 1960s and transferred to the Patrol Flotilla and later to the 7th Missile Flotilla. They were then used for sea patrol and as anti-submarine warfare
vessels. They were stricken from the Finnish Navy list in the 1990s. The three later vessels, "Ruissalo", "Raisio" and "Röyttä", were somewhat larger and the
vessels are therefore sometimes referred to as the Rihtniemi and "Ruissalo" classes. However, the Finnish Navy used the designation R class for all five
vessels.
</item 8>

<item 9>
Walrus-class submarine
The "Walrus"-class submarine is the only submarine class currently in operation in the Royal Netherlands Navy. The boats have been in service since 1990 and are
all named after sea mammals.
</item 9>

<item 10>
Warrior-class ironclad
The "Warrior"-class ironclads were a class of two warships built for the Royal Navy between 1859 and 1862, the first ocean-going ironclads with iron hulls ever
constructed. The ships were designed as armoured frigates in response to an invasion scare sparked by the launch of the and her three sisters in 1858. They were
initially armed with a mix of rifled breech-loading and muzzle-loading smoothbore guns, but the Armstrong breech-loading guns proved unreliable and were
ultimately withdrawn from service.
</item 10>

<item 11>
Lake-class patrol vessel
The Lake-class patrol vessel was a class of patrol vessels built in 1974 for the Royal New Zealand Navy by the British boat builders Brooke Marine.
</item 11>

<item 12>
German submarine U-109 (1940)
The German submarine "U-109" was a Type IXB U-boat of Nazi Germany's "Kriegsmarine" that operated during World War II. She conducted nine war-patrols, sinking
12 ships and damaging one. All but one of these successes were during the six patrols she carried out under the command of the U-boat ace, Heinrich Bleichrodt.
</item 12>

<item 13>
HMS Bristol (D23)
HMS "Bristol" (D23) is a Type 82 destroyer, the only vessel of her class to be built for the Royal Navy. Originally intended as the first of a class of large
destroyers to escort the CVA-01 aircraft carriers projected to come into service in the early 1970s, "Bristol" turned out to be a unique ship: the rest of the
class were cancelled with the CVA-01 carriers in the 1966 Strategic Defence Review. Following a long career which included the Falklands War, she was converted
into a training ship in 1987 and continues to serve in that role. HMS "Bristol" is named after the English city of Bristol.
</item 13>

<item 14>
Battle of the Bay of Biscay
The Battle of the Bay of Biscay was a naval action that took place on 28 December 1943 during World War II as part of the Atlantic campaign. The battle took
place in the Bay of Biscay between two light cruisers of the British Royal Navy, and a destroyer and a torpedo boat flotilla of the German Kriegsmarine hoping
to intercept and escort a blockade runner. The battle was fought as part of the Allied Operation Stonewall which was to intercept German blockade runners off
the west coast of France. In the confused action that followed the two British cruisers HMS "Enterprise" and HMS "Glasgow" respectively sank "T26", together
with her sister ship "T25" and the destroyer "Z27".
</item 14>

<item 15>
Robert Walmsley
Robert Walmsley was born in Aberdeen, Scotland, on 1 February 1941 and was educated at Fettes College in Edinburgh. He joined the Royal Navy as a Dartmouth
Cadet in 1958, and went on to read Mechanical Sciences at Queens' College, Cambridge, before taking up a range of seagoing appointments, mainly in submarines,
developing an expertise in nuclear propulsion. During his naval career he was at times Chairman of the Naval Nuclear Technical Safety Panel and Director
General, Submarines. For three years, he was the Assistant Chief of the Defence Staff for Communications, Command, Control and Information Systems. His final
naval appointment (in 1994) was as Controller of the Navy and member of the Navy Board as a vice admiral. He was appointed a Knight Commander of the Order of
the Bath in 1995.
</item 15>

<item 16>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 16>

<item 17>
SM UB-27
SM "UB-27" was a German Type UB II submarine or U-boat in the German Imperial Navy () during World War I. The U-boat was ordered on 30 April 1915 and launched
on 10 February 1916. She was commissioned into the German Imperial Navy on 23 February 1916 as SM "UB-27". "UB-27" sank 11 ships in 17 patrols for a total of .
</item 17>

<item 18>
German submarine U-751
German submarine "U-751" was a Type VIIC U-boat built for Nazi Germany's "Kriegsmarine" for service during World War II. Built as yard number 134 of the
Kriegsmarinewerft shipyard in Wilhelmshaven, she was commissioned on 31 January 1941. She served with 7th U-boat Flotilla until 1 June as a training boat, and
as an operational boat until 17 July 1942, under the command of "Korvettenkapitän" Gerhard Bigalk. "U-751" served in seven patrols with the 7th U-boat Flotilla,
sinking the escort carrier . The U-boat was attacked with depth charges from aircraft on 17 July 1942 and sank with the loss of all 48 crew members.
</item 18>

<item 19>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 19>

<item 20>
HMAS Doomba
HMAS "Doomba was a Royal Australian Navy (RAN) warship of World War II. Built for the Royal Navy around the end of World War I as the Hunt-class minesweeper HMS
"Wexford, the ship only saw two years of service before she was decommissioned in 1921 and sold to the Doomba Shipping Company. The vessel was renamed SS
"Doomba", converted into a passenger ship, and operated in the waters around Brisbane until 1939, when she was requisitioned by the RAN for wartime service.
Serving first as an auxiliary minehunter, then an auxiliary anti-submarine vessel, HMAS "Doomba" was purchased outright by the RAN in 1940, and served until
early 1946, when she was sold and converted into a linseed oil lighter. "Doomba" was scuttled off Dee Why, New South Wales in 1976.
</item 20>
=== END ITEM id=109e155deab7b6c7 ===
