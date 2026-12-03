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

=== ITEM id=c96addc31bf3a236 ===
Gold sentences and facts:
Sentence 0: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 0.0: Charles Mingus was born in Nogales, Arizona.
  Fact 0.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 0.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 0.3: Charles Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 0.4: Charles Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 0.5: Charles Mingus was the third great-grandson of the family's founding patriarch.
  Fact 0.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 0.7: Charles Mingus's ancestors included German American, African American, and Native American people.
Sentence 1: Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on three of the cuts and playing piano throughout.
  Fact 1.0: Oh Yeah is a 1962 album by jazz musician Charles Mingus.
  Fact 1.1: Oh Yeah was recorded in 1961.
  Fact 1.2: On Oh Yeah, the leader Charles Mingus, mainly known as a bassist and composer, sings on three of the cuts.
  Fact 1.3: On Oh Yeah, Charles Mingus plays piano throughout.
Sentence 2: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 2.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 2.1: Tucson is located 60 mi (97 km) north of the United States - Mexico border.
  Fact 2.2: The 2010 United States Census puts Tucson's population at 520,116.
  Fact 2.3: The 2010 United States Census puts Tucson's metropolitan area population at 980,263.
  Fact 2.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 2.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 2.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 2.7: Tucson is the largest city in southern Arizona.
  Fact 2.8: Tucson is the second largest city in Arizona after Phoenix.
  Fact 2.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 2.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 3: By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in 1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
  Fact 3.0: By 1900, 7,531 people lived in Tucson.
  Fact 3.1: Tucson's population increased gradually to 13,913 in 1910.
  Fact 3.2: At about 1910, the U.S. Veterans Administration had begun construction on the present Veterans Hospital.
  Fact 3.3: Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war.
  Fact 3.4: Veterans came to Tucson after the war because of its clean dry air.
  Fact 3.5: Tucson's population increased to 20,292 in 1920.
  Fact 3.6: Tucson's population increased to 36,818 in 1940.
  Fact 3.7: In 2006 the population of Pima County, in which Tucson is located, passed one million.
  Fact 3.8: The City of Tucson's population was 535,000 in 2006.

Retrieved items:
<item 1>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 1>

<item 2>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 2>

<item 3>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 3>

<item 4>
Oklahoma City
As of the 2010 census, there were 579,999 people, 230,233 households, and 144,120 families residing in the city. The population density was 956.4 inhabitants
per square mile (321.9/km²). There were 256,930 housing units at an average density of 375.9 per square mile (145.1/km²).
</item 4>

<item 5>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 5>

<item 6>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 6>

<item 7>
Tucson, Arizona
By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun
construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson
after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in
1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
</item 7>

<item 8>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 8>

<item 9>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 9>

<item 10>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 10>

<item 11>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 11>

<item 12>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 12>

<item 13>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 13>

<item 14>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 14>

<item 15>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 15>

<item 16>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 16>

<item 17>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 17>

<item 18>
Elk Point, South Dakota
As of the census of 2010, there were 1,963 people, 770 households, and 505 families residing in the city. The population density was 1,443.4 inhabitants per
square mile (557.3/km2). There were 830 housing units at an average density of 610.3 per square mile (235.6/km2). The racial makeup of the city was 97.0% White,
0.3% African American, 0.6% Native American, 0.2% Asian, 0.8% from other races, and 1.2% from two or more races. Hispanic or Latino of any race were 1.5% of the
population.
</item 18>

<item 19>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 19>

<item 20>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 20>

<item 21>
Detroit
Detroit (/dᵻˈtrɔɪt/) is the most populous city in the U.S. state of Michigan, the fourth-largest city in the Midwest and the largest city on the United
States–Canada border. It is the seat of Wayne County, the most populous county in the state. Detroit's metropolitan area, known as Metro Detroit, is home to 5.3
million people, making it the fourteenth-most populous metropolitan area in the United States and the second-largest in the Midwestern United States (behind
Chicago). It is a major port on the Detroit River, a strait that connects the Great Lakes system to the Saint Lawrence Seaway. The City of Detroit anchors the
second-largest economic region in the Midwest, behind Chicago, and the thirteenth-largest in the United States.
</item 21>

<item 22>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 22>

<item 23>
Oklahoma City
Oklahoma City is the principal city of the eight-county Oklahoma City Metropolitan Statistical Area in Central Oklahoma and is the state's largest urbanized
area. Based on population rank, the metropolitan area was the 42nd largest in the nation as of 2012.
</item 23>

<item 24>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 24>

<item 25>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 25>

<item 26>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 26>

<item 27>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 27>

<item 28>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 28>

<item 29>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 29>

<item 30>
Oh Yeah (Charles Mingus album)
Oh Yeah is a 1962 album by jazz musician Charles Mingus. It was recorded in 1961, and features the leader (mainly known as a bassist and composer) singing on
three of the cuts and playing piano throughout.
</item 30>

<item 31>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 31>

<item 32>
Otis, Kansas
Otis is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 282.
</item 32>

<item 33>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 33>

<item 34>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 34>

<item 35>
Oklahoma
Oklahoma (/ ˌoʊkləˈhoʊmə / (listen); Pawnee: Uukuhuúwa, Cayuga: Gahnawiyoˀgeh) is a state in the South Central region of the United States. It is the 20th-most
extensive and the 28th-most populous of the 50 United States. The state's name is derived from the Choctaw words okla and humma, meaning ``red people. ''It is
also known informally by its nickname,`` The Sooner State,'' in reference to the non-Native settlers who staked their claims on land before the official opening
date and the Indian Appropriations Act of 1889, which dramatically increased European - American settlement in the Indian Territory. Oklahoma Territory and
Indian Territory were merged and Indian was dropped from the name. On November 16, 1907, Oklahoma became the 46th state to enter the union. Its residents are
known as Oklahomans, or informally as Okies, and its capital and largest city is Oklahoma City.
</item 35>

<item 36>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 36>

<item 37>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 37>

<item 38>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 38>

<item 39>
Panora, Iowa
As of the census of 2010, there were 1,124 people, 460 households, and 286 families residing in the city. The population density was 624.4 inhabitants per
square mile (241.1/km2). There were 522 housing units at an average density of 290.0 per square mile (112.0/km2). The racial makeup of the city was 98.5% White,
0.2% African American, 0.4% Asian, 0.1% from other races, and 0.9% from two or more races. Hispanic or Latino of any race were 1.4% of the population.
</item 39>

<item 40>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 40>

<item 41>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 41>

<item 42>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 42>

<item 43>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 43>

<item 44>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 44>

<item 45>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 45>

<item 46>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 46>

<item 47>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 47>

<item 48>
Bowling Green, Missouri
As of the census of 2000, there were 3,260 people, 1,290 households, and 798 families residing in the city. The population density was 1,677.0 people per square
mile (648.8/km²). There were 1,420 housing units at an average density of 730.5 per square mile (282.6/km²). The racial makeup of the city was 90.64% White,
7.67% African American, 0.12% Native American, 0.18% Asian, 0.21% from other races, and 1.17% from two or more races. Hispanic or Latino of any race were 0.74%
of the population.
</item 48>

<item 49>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 49>

<item 50>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 50>
=== END ITEM id=c96addc31bf3a236 ===

=== ITEM id=b708caeb93faa0c7 ===
Gold sentences and facts:
Sentence 0: USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices, such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as separate power chargers for portable devices.
  Fact 0.0: USB was designed to standardize the connection of computer peripherals to personal computers.
  Fact 0.1: USB was designed to standardize the connection of computer peripherals, including keyboards, pointing devices, digital cameras, printers, portable media players, disk drives and network adapters, to personal computers.
  Fact 0.2: USB was designed to both communicate with and supply electric power to computer peripherals.
  Fact 0.3: USB has become commonplace on other devices, such as smartphones, PDAs and video game consoles.
  Fact 0.4: USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports.
  Fact 0.5: USB has effectively replaced separate power chargers for portable devices.
Sentence 1: A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request high-power, and get it if available on the providing bus.
  Fact 1.0: A unit load is defined as 100 mA in USB 1.x and 2.0.
  Fact 1.1: A unit load is defined as 150 mA in USB 3.0.
  Fact 1.2: A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500 mA).
  Fact 1.3: A device may draw a maximum of six unit loads from a port in USB 3.0 (900 mA).
  Fact 1.4: There are two types of devices: low-power and high-power.
  Fact 1.5: A low-power device (such as a USB HID) draws at most one unit load.
  Fact 1.6: A low-power device has a minimum operating voltage of 4.4 V in USB 2.0.
  Fact 1.7: A low-power device has a minimum operating voltage of 4 V in USB 3.0.
  Fact 1.8: A high-power device draws at most the maximum number of unit loads the standard permits.
  Fact 1.9: Every device functions initially as low-power, including high-power functions during their low-power enumeration phases.
  Fact 1.10: A device may request high-power and get it if available on the providing bus.

Retrieved items:
<item 1>
USB
These and other differences reflect the differing design goals of the two buses: USB was designed for simplicity and low cost, while FireWire was designed for
high performance, particularly in time-sensitive applications such as audio and video. Although similar in theoretical maximum transfer rate, FireWire 400 is
faster than USB 2.0 Hi-Bandwidth in real-use, especially in high-bandwidth use such as external hard-drives. The newer FireWire 800 standard is twice as fast as
FireWire 400 and faster than USB 2.0 Hi-Bandwidth both theoretically and practically. However, Firewire's speed advantages rely on low-level techniques such as
direct memory access (DMA), which in turn have created opportunities for security exploits such as the DMA attack.
</item 1>

<item 2>
USB
The original USB 1.0 specification, which was introduced in January 1996, defined data transfer rates of 1.5 Mbit/s "Low Speed" and 12 Mbit/s "Full Speed".
Microsoft Windows 95, OSR 2.1 provided OEM support for the devices. The first widely used version of USB was 1.1, which was released in September 1998. The 12
Mbit/s data rate was intended for higher-speed devices such as disk drives, and the lower 1.5 Mbit/s rate for low data rate devices such as joysticks. Apple
Inc.'s iMac was the first mainstream product with USB and the iMac's success popularized USB itself. Following Apple's design decision to remove all legacy
ports from the iMac, many PC manufacturers began building legacy-free PCs, which led to the broader PC market using USB as a standard.
</item 2>

<item 3>
USB
The micro plug design is rated for at least 10,000 connect-disconnect cycles, which is more than the mini plug design. The micro connector is also designed to
reduce the mechanical wear on the device; instead the easier-to-replace cable is designed to bear the mechanical wear of connection and disconnection. The
Universal Serial Bus Micro-USB Cables and Connectors Specification details the mechanical characteristics of micro-A plugs, micro-AB receptacles (which accept
both micro-A and micro-B plugs), and micro-B plugs and receptacles, along with a standard-A receptacle to micro-A plug adapter.
</item 3>

<item 4>
USB
USB 2.0 provides for a maximum cable length of 5 meters for devices running at Hi Speed (480 Mbit/s). The primary reason for this limit is the maximum allowed
round-trip delay of about 1.5 μs. If USB host commands are unanswered by the USB device within the allowed time, the host considers the command lost. When
adding USB device response time, delays from the maximum number of hubs added to the delays from connecting cables, the maximum acceptable delay per cable
amounts to 26 ns. The USB 2.0 specification requires that cable delay be less than 5.2 ns per meter (192 000 km/s, which is close to the maximum achievable
transmission speed for standard copper wire).
</item 4>

<item 5>
USB
The design architecture of USB is asymmetrical in its topology, consisting of a host, a multitude of downstream USB ports, and multiple peripheral devices
connected in a tiered-star topology. Additional USB hubs may be included in the tiers, allowing branching into a tree structure with up to five tier levels. A
USB host may implement multiple host controllers and each host controller may provide one or more USB ports. Up to 127 devices, including hub devices if
present, may be connected to a single host controller. USB devices are linked in series through hubs. One hub—built into the host controller—is the root hub.
</item 5>

<item 6>
USB
A unit load is defined as 100 mA in USB 1.x and 2.0, and 150 mA in USB 3.0. A device may draw a maximum of five unit loads from a port in USB 1.x and 2.0 (500
mA), or six unit loads in USB 3.0 (900 mA). There are two types of devices: low-power and high-power. A low-power device (such as a USB HID) draws at most
one-unit load, with minimum operating voltage of 4.4 V in USB 2.0, and 4 V in USB 3.0. A high-power device draws, at most, the maximum number of unit loads the
standard permits. Every device functions initially as low-power (including high-power functions during their low-power enumeration phases), but may request
high-power, and get it if available on the providing bus.
</item 6>

<item 7>
USB
Firstly conceived and still used today for optical storage devices (CD-RW drives, DVD drives, etc.), several manufacturers offer external portable USB hard disk
drives, or empty enclosures for disk drives. These offer performance comparable to internal drives, limited by the current number and types of attached USB
devices, and by the upper limit of the USB interface (in practice about 30 MB/s for USB 2.0 and potentially 400 MB/s or more for USB 3.0). These external drives
typically include a "translating device" that bridges between a drive's interface to a USB interface port. Functionally, the drive appears to the user much like
an internal drive. Other competing standards for external drive connectivity include eSATA, ExpressCard, FireWire (IEEE 1394), and most recently Thunderbolt.
</item 7>

<item 8>
USB
USB was designed to standardize the connection of computer peripherals (including keyboards, pointing devices, digital cameras, printers, portable media
players, disk drives and network adapters) to personal computers, both to communicate and to supply electric power. It has become commonplace on other devices,
such as smartphones, PDAs and video game consoles. USB has effectively replaced a variety of earlier interfaces, such as serial and parallel ports, as well as
separate power chargers for portable devices.
</item 8>

<item 9>
USB
Some non-standard USB devices use the 5 V power supply without participating in a proper USB network, which negotiates power draw with the host interface. These
are usually called USB decorations.[citation needed] Examples include USB-powered keyboard lights, fans, mug coolers and heaters, battery chargers, miniature
vacuum cleaners, and even miniature lava lamps. In most cases, these items contain no digital circuitry, and thus are not standard compliant USB devices. This
may cause problems with some computers, such as drawing too much current and damaging circuitry. Prior to the Battery Charging Specification, the USB
specification required that devices connect in a low-power mode (100 mA maximum) and communicate their current requirements to the host, which then permits the
device to switch into high-power mode.
</item 9>

<item 10>
USB
The IEEE 802.3af Power over Ethernet (PoE) standard specifies a more elaborate power negotiation scheme than powered USB. It operates at 48 V DC and can supply
more power (up to 12.95 W, PoE+ 25.5 W) over a cable up to 100 meters compared to USB 2.0, which provides 2.5 W with a maximum cable length of 5 meters. This
has made PoE popular for VoIP telephones, security cameras, wireless access points and other networked devices within buildings. However, USB is cheaper than
PoE provided that the distance is short, and power demand is low.
</item 10>
=== END ITEM id=b708caeb93faa0c7 ===

=== ITEM id=1034045ac3f113a5 ===
Gold sentences and facts:
Sentence 0: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 0.0: Scion is a marque of Toyota.
  Fact 0.1: Scion is discontinued.
  Fact 0.2: Scion started in 2003.
  Fact 0.3: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 0.4: The Scion brand primarily featured sports compact vehicles.
  Fact 0.5: The Scion brand's sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 0.6: The Scion brand featured a simplified 'pure price' model.
  Fact 0.7: The Scion brand eschewed trim levels in favor of a single trim for each vehicle.
  Fact 0.8: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 0.9: The name 'Scion' means the descendant of a family or heir.
  Fact 0.10: The name 'Scion' refers to the brand's cars.
  Fact 0.11: The name 'Scion' refers to the brand's owners.
  Fact 0.12: Scion first soft launched in the United States at selected Toyota dealers in California.
  Fact 0.13: The soft launch was in June 2003.
  Fact 0.14: Scion expanded nationwide by February 2004.
  Fact 0.15: Scion expanded into Canada in 2010.
  Fact 0.16: Scion aimed to target the generation Y demographic.
  Fact 0.17: Scion primarily relied on guerrilla marketing techniques.
  Fact 0.18: Scion primarily relied on viral marketing techniques.
Sentence 1: VTEC (Variable Valve Timing & Lift Electronic Control) is a system developed by Honda to improve the volumetric efficiency of a four-stroke internal combustion engine, resulting in higher performance at high RPM, and lower fuel consumption at low RPM. The VTEC system uses two (or occasionally three) camshaft profiles and hydraulically selects between profiles. It was invented by Honda engineer Ikuo Kajitani. It is distinctly different from standard VVT (variable valve timing) systems which change only the valve timings and do not change the camshaft profile or valve lift in any way.
  Fact 1.0: VTEC is a system developed by Honda.
  Fact 1.1: VTEC stands for Variable Valve Timing & Lift Electronic Control.
  Fact 1.2: The VTEC system is designed to improve the volumetric efficiency of a four-stroke internal combustion engine.
  Fact 1.3: The VTEC system results in higher performance at high RPM.
  Fact 1.4: The VTEC system results in lower fuel consumption at low RPM.
  Fact 1.5: The VTEC system uses two (or occasionally three) camshaft profiles.
  Fact 1.6: The VTEC system hydraulically selects between camshaft profiles.
  Fact 1.7: The VTEC system was invented by Honda engineer Ikuo Kajitani.
  Fact 1.8: VTEC is distinctly different from standard VVT (variable valve timing) systems.
  Fact 1.9: Standard VVT systems change only the valve timings.
  Fact 1.10: Standard VVT systems do not change the camshaft profile or valve lift in any way.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 2.2: The larger cars included the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 2.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, power windows and central locking.
  Fact 2.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 2.6: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 2.7: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 2.8: The luxury divisions were established to distinguish them from their mass-market brands.

Retrieved items:
<item 1>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 1>

<item 2>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 2>

<item 3>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 3>

<item 4>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 4>

<item 5>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 5>

<item 6>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 6>

<item 7>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 7>

<item 8>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 8>

<item 9>
Norfolk Assembly
Norfolk Assembly was a Ford manufacturing plant that opened on April 20, 1925 on the Elizabeth River, near downtown Norfolk, Virginia -- closing in 2007.
</item 9>

<item 10>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 10>
=== END ITEM id=1034045ac3f113a5 ===

=== ITEM id=659aa22ff3a50368 ===
Gold sentences and facts:
Sentence 0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the largest completely within the state.
  Fact 0.0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland.
  Fact 0.1: There are three main river drainages for central Maryland.
  Fact 0.2: The Potomac River lies to the west of central Maryland and passes through Washington, D.C.
  Fact 0.3: The Patapsco River lies to the northeast of central Maryland and passes through Baltimore.
  Fact 0.4: The Patuxent River lies between the Potomac River and the Patapsco River.
  Fact 0.5: The Patuxent watershed had a rapidly growing population of 590,769 in 2000.
  Fact 0.6: The Patuxent River is the largest river entirely within Maryland.
  Fact 0.7: The Patuxent River is the longest river entirely within Maryland.
  Fact 0.8: The Patuxent watershed is the largest watershed completely within Maryland.
Sentence 1: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in 4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
  Fact 1.0: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years.
  Fact 1.1: A UK Kennel Club survey puts the average lifespan of the breed at 9.85 years.
  Fact 1.2: A US breed club survey puts the average lifespan of the breed at 9.4 years.
  Fact 1.3: 1 in 4 of the breed lived to 13 years or more.
  Fact 1.4: 1 in 5 of the breed do not live past 5 years.

Retrieved items:
<item 1>
Picard River
The Picard River is a river in Dominica. It rises on the northern slopes of Morne Diablotins, flowing northwest to reach the Caribbean Sea at Prince Rupert Bay
on the country's northwestern coast, close to the town of Portsmouth.
</item 1>

<item 2>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 2>

<item 3>
Chesapeake Bay Retriever
A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in
4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
</item 3>

<item 4>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 4>

<item 5>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 5>

<item 6>
Golden Retriever
The Golden Retriever was originally bred in Scotland in the mid-19th century. At that time, wildfowl hunting was a popular sport for the wealthy Scottish elite,
but the existing retriever breeds were inadequate for retrieving downed game from both water and land. Retrieving from both land and water was necessary because
the hunting grounds of the time were pocketed with marshy ponds and rivers. Consequently, the best water spaniels were crossed with the existing retrievers,
resulting in the establishment of the breed today known as the Golden Retriever. The Golden Retriever was first developed near Glen Affric in Scotland, at
``Guisachan '', the highland estate of Dudley Marjoribanks, 1st Baron Tweedmouth. For many years, what breeds were originally crossed was disputed, but in 1952,
the publication of Marjoribanks' breeding records from 1835 to 1890 dispelled the myth concerning the purchase of a whole troupe of Russian tracker sheepdogs
from a visiting circus; instead it details a careful line - breeding program. Commonly, the breed is said to have originated from the Russian tracker.
</item 6>

<item 7>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 7>

<item 8>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 8>

<item 9>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 9>

<item 10>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 10>
=== END ITEM id=659aa22ff3a50368 ===

=== ITEM id=bde7caec7054c0b4 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the regions through a series of conquests beginning in 1902.
  Fact 0.4: The first of these conquests, in 1902, was the capture of Riyadh.
  Fact 0.5: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.6: Saudi Arabia has since been an absolute monarchy.
  Fact 0.7: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.8: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.9: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.10: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.11: This name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.12: Al-Masjid al-Haram and Al-Masjid an-Nabawi are the two holiest places in Islam.
  Fact 0.13: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.14: As of 2013, 20 million of the population were Saudi nationals.
  Fact 0.15: As of 2013, 8 million of the population were foreigners.
  Fact 0.16: As of 2017, the population is 33 million.
  Fact 0.17: The state's official language is Arabic.
Sentence 1: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 1.0: The term 'Near East' fell into disgrace in diplomatic and military circles.
  Fact 1.1: The term 'Middle East' subsequently prevailed.
  Fact 1.2: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 1.3: The Near East and the Middle East are not generally considered distinct regions as they were at their original definition.
Sentence 2: Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas. However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the Persian Gulf.
  Fact 2.0: Desalination is an artificial process converting saline water (generally sea water) to fresh water.
  Fact 2.1: The most common desalination processes are distillation and reverse osmosis.
  Fact 2.2: Desalination is currently expensive compared to most alternative sources of water.
  Fact 2.3: Only a very small fraction of total human use is satisfied by desalination.
  Fact 2.4: Desalination is usually only economically practical for high-valued uses, such as household and industrial uses, in arid areas.
  Fact 2.5: There is growth in desalination for agricultural use.
  Fact 2.6: There is growth in desalination for highly populated areas such as Singapore or California.
  Fact 2.7: The most extensive use of desalination is in the Persian Gulf.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 3.4: Saudi Arabia has extensive coastlines on the Persian Gulf and Red Sea.
  Fact 3.5: These coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 3.6: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The exact size of Saudi Arabia remains unknown because of the undefined boundaries.
  Fact 3.9: The Republic of Yemen was formerly two separate countries.
  Fact 3.10: The two former countries were the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.11: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 3.12: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.13: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.14: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas.
  Fact 3.15: In the early 1990s, population distribution varied greatly among the densely populated interior oases.
  Fact 3.16: In the early 1990s, population distribution varied greatly among the vast, almost empty deserts.

Retrieved items:
<item 1>
Cotton
Since cotton is somewhat salt and drought tolerant, this makes it an attractive crop for arid and semiarid regions. As water resources get tighter around the
world, economies that rely on it face difficulties and conflict, as well as potential environmental problems. For example, improper cropping and irrigation
practices have led to desertification in areas of Uzbekistan, where cotton is a major export. In the days of the Soviet Union, the Aral Sea was tapped for
agricultural irrigation, largely of cotton, and now salination is widespread.
</item 1>

<item 2>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 2>

<item 3>
History of Central Asia
With the collapse of the Soviet Union in 1991, five Central Asian countries gained independence -- Kazakhstan, Uzbekistan, Turkmenistan, Kyrgyzstan, and
Tajikistan. In all of the new states, former Communist Party officials retained power as local strongmen.
</item 3>

<item 4>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 4>

<item 5>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 5>

<item 6>
Water resources
Desalination is an artificial process by which saline water (generally sea water) is converted to fresh water.  The most common desalination processes are
distillation and reverse osmosis.  Desalination is currently expensive compared to most alternative sources of water, and only a very small fraction of total
human use is satisfied by desalination. It is usually only economically practical for high-valued uses (such as household and industrial uses) in arid areas.
However, there is growth in desalination for agricultural use, and highly populated areas such as Singapore or California. The most extensive use is in the
Persian Gulf.
</item 6>

<item 7>
Kazakhstan
The steppe is characterised by large areas of grasslands and sandy regions. Major seas, lakes and rivers include the Aral Sea, Lake Balkhash and Lake Zaysan,
the Charyn River and gorge and the Ili, Irtysh, Ishim, Ural and Syr Darya rivers.
</item 7>

<item 8>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 8>

<item 9>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 9>

<item 10>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 10>
=== END ITEM id=bde7caec7054c0b4 ===

=== ITEM id=47f6f996ea7b4b81 ===
Gold sentences and facts:
Sentence 0: Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of the first commercially available document imaging systems, and law firm software.
  Fact 0.0: Smallwood moved to New Orleans.
  Fact 0.1: Smallwood worked for Burroughs Corporation in New Orleans.
  Fact 0.2: Burroughs Corporation was later renamed Unisys after a merger with Sperry.
  Fact 0.3: Smallwood implemented mainframe computer and document management systems for commercial banks.
  Fact 0.4: Smallwood implemented mainframe computer and document management systems for the Federal Reserve Bank branch in New Orleans.
  Fact 0.5: Smallwood later worked for Wang Laboratories.
  Fact 0.6: At Wang Laboratories, Smallwood implemented some of the first commercially available document imaging systems.
  Fact 0.7: At Wang Laboratories, Smallwood implemented law firm software.
Sentence 1: Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united", "information" and "systems".
  Fact 1.0: Unisys was formed in 1986.
  Fact 1.1: Unisys was formed through the merger of mainframe corporations Sperry and Burroughs.
  Fact 1.2: Burroughs bought Sperry for $4.8 billion.
  Fact 1.3: The name Unisys was chosen from over 31,000 submissions in an internal competition.
  Fact 1.4: Christian L Machen submitted the word "Unisys".
  Fact 1.5: The word "Unisys" was composed of parts of the words "united", "information" and "systems".

Retrieved items:
<item 1>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 1>

<item 2>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 2>

<item 3>
John Burroughs Medal
The "John Burroughs Medal" , named for nature writer John Burroughs (1837–1921), is awarded each year in April by the John Burroughs Association to the author
of a book that the association has judged to be distinguished in the field of natural history. Only twice has the award been given to a work of fiction.
</item 3>

<item 4>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 4>

<item 5>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 5>

<item 6>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 6>

<item 7>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 7>

<item 8>
The Man-Eater
The Man-Eater is a short adventure novel by American writer Edgar Rice Burroughs, written in May 1915, originally as a movie treatment. His working title for
the piece was Ben, King of Beasts. "The Man-Eater" is one of Burrough's rarer works. It was first published as a serial in the "New York Evening World"
newspaper under the present title from November 15–20, 1915, but did not appear in book form in Burroughs' lifetime. The first book edition was issued by Lloyd
Arthur Eshbach's "Fantasy Press" fanzine in 1955; it then appeared in the collection "Beyond Thirty and The Man-Eater", published by Science-Fiction & Fantasy
Publications in 1957. It was reprinted in paperback (without the hyphen in the title) as "The Man Eater: Ben, King of Beasts" by Fantasy House in 1974.
</item 8>

<item 9>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 9>

<item 10>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 10>

<item 11>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 11>

<item 12>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 12>

<item 13>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 13>

<item 14>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 14>

<item 15>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 15>

<item 16>
MicroProse
In 1993, the company lost most of their UK-based personnel and became a subsidiary of Spectrum HoloByte. Subsequent cuts and corporate policies led to Sid
Meier, Jeff Briggs and Brian Reynolds leaving and forming Firaxis Games in 1996, as MicroProse closed its ex-Simtex development studio in Austin, Texas. In
1998, following an unsuccessful buyout attempt by GT Interactive Software, the struggling MicroProse (Spectrum HoloByte) became a wholly owned subsidiary of
Hasbro Interactive and its development studios in Alameda, California and Chapel Hill, North Carolina were closed the following year. In 2001, MicroProse ceased
to exist as an entity and Hasbro Interactive sold the MicroProse intellectual properties to Infogrames Entertainment, SA. MicroProse UK's former main office in
Chipping Sodbury was closed in 2002, followed by the company's former headquarters in Hunt Valley, Maryland in 2003.
</item 16>

<item 17>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 17>

<item 18>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 18>

<item 19>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 19>

<item 20>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 20>
=== END ITEM id=47f6f996ea7b4b81 ===
