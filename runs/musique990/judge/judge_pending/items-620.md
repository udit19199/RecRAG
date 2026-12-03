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

=== ITEM id=51fcab60e8873446 ===
Gold sentences and facts:
Sentence 0: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 0.0: Alpena Power Company is a public utility company.
  Fact 0.1: Alpena Power Company provides electricity to most of Alpena County, Michigan.
  Fact 0.2: Alpena Power Company provides electricity to southeastern Presque Isle County.
  Fact 0.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County.
  Fact 0.4: The headquarters of Alpena Power Company are located in Alpena, Michigan.
  Fact 0.5: Alpena Power Company was founded in 1881.
  Fact 0.6: Alpena Power Company was founded by George N. Fletcher.
Sentence 1: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 1.0: The largest municipality by population in Georgia is Atlanta, with 420,003 residents.
  Fact 1.1: The smallest municipality by population in Georgia is Edge Hill, with 24 residents.
  Fact 1.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county.
  Fact 1.3: Augusta spans 302.47 sq mi (783.4 km).
  Fact 1.4: Edge Hill and Santa Claus are tied for the smallest municipality by land area in Georgia.
  Fact 1.5: Edge Hill and Santa Claus each span 0.18 sq mi (0.47 km).
Sentence 2: Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school is south of the city of Stone Mountain.
  Fact 2.0: Redan High School is a public secondary school of the DeKalb County School District.
  Fact 2.1: Redan High School is located in unincorporated DeKalb County, Georgia, United States.
  Fact 2.2: Redan High School is south of the city of Stone Mountain.
Sentence 3: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 3.0: Sno*Drift is a rally racing event held annually in Montmorency County, Michigan.
  Fact 3.1: Sno*Drift has headquarters in Atlanta, Michigan.
  Fact 3.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season.
  Fact 3.3: Sno*Drift is currently organized into three distinct rallies.
  Fact 3.4: The Sno*Drift rallies are: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days.
  Fact 3.5: Competitors may be entered in any or all of the Sno*Drift events simultaneously.

Retrieved items:
<item 1>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 1>

<item 2>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 2>

<item 3>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 3>

<item 4>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 4>

<item 5>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 5>

<item 6>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 6>

<item 7>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 7>

<item 8>
Ward Township, Randolph County, Indiana
Ward Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 1,109 and it contained 495 housing units.
</item 8>

<item 9>
Pulaski High School
Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and
Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
</item 9>

<item 10>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 10>

<item 11>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 11>

<item 12>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 12>

<item 13>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 13>

<item 14>
List of municipalities in Georgia (U.S. state)
The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents.
The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied
for the smallest at 0.18 sq mi (0.47 km) each.
</item 14>

<item 15>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 15>

<item 16>
Mecklenburg County, North Carolina
Mecklenburg County is a county located on the border in the southwestern part of the state of North Carolina, in the United States. As of the 2010 census, the
population was 919,628. It increased to 1,034,070 as of the 2015 estimate, making it the most populous county in North Carolina and the first county in the
Carolinas to surpass 1 million in population. Its county seat and largest city is Charlotte.
</item 16>

<item 17>
Richhill Township, Greene County, Pennsylvania
Richhill Township is a township in Greene County, Pennsylvania, United States. The population was 896 at the 2010 census, down from 1,062 at the 2000 census.
Ryerson Station State Park is a Pennsylvania state park on Duke Lake in the township.
</item 17>

<item 18>
Greenville County, South Carolina
Greenville County is a county located in the state of South Carolina, in the United States. As of the 2010 census, the population was 451,225, making it the
most populous county in the state. In 2017, the estimated population of the county was 506,837. Its county seat is Greenville. The county is also home to the
Greenville County School District, the largest school system in South Carolina. County government is headquartered at Greenville County Square.
</item 18>

<item 19>
Grant Park, Atlanta
Grant Park refers to the oldest city park in Atlanta, Georgia, United States, as well as the Victorian neighborhood surrounding it.
</item 19>

<item 20>
Troy Independent School District
Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities
of Pendleton, Belfalls, and Oenaville.
</item 20>

<item 21>
Almond Township, Big Stone County, Minnesota
Almond Township is a township in Big Stone County, Minnesota, United States. The population was 190 as of the 2000 census. Almond Township was organized in
1880.
</item 21>

<item 22>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 22>

<item 23>
Gaylord High School
Gaylord High School is located in Gaylord, Michigan, United States. It is the fifth-largest high school in the Big North Athletic Conference, serving
approximately 1019 students in grades 9-12. This classifies it as a "Class A" high school. GHS is part of Gaylord Community Schools. Its location places it in
the MHSAA's Big North Conference and the MSBOA's District II. GHS employs 53 teachers. , the Principal is Chris Hodges.
</item 23>

<item 24>
Harrisburg, South Dakota
As of the census of 2010, there were 4,089 people, 1,423 households, and 1,133 families residing in the city. The population density was 1,648.8 inhabitants per
square mile (636.6/km2). There were 1,507 housing units at an average density of 607.7 per square mile (234.6/km2). The racial makeup of the city was 96.8%
White, 0.5% African American, 0.2% Native American, 0.3% Asian, 0.2% from other races, and 2.0% from two or more races. Hispanic or Latino of any race were 1.3%
of the population.
</item 24>

<item 25>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 25>

<item 26>
Roaring Creek, North Carolina
Roaring Creek is an unincorporated community in Avery County, North Carolina, United States. The community was named after Roaring Creek, which flows in the
area. The community is located along US 19-E, between the communities of Frank and Plumtree.
</item 26>

<item 27>
Mount Wilkinson
Mount Wilkinson is a low mountain immediately north-northwest of and directly overlooking downtown Vinings, in southeast Cobb County, Georgia, USA. Although it
rises significantly from the surrounding terrain, it is actually at or slightly below the average elevation for the region, as it is in the Chattahoochee River
valley. Formerly called Signal Mountain, today it is commonly known as Vinings Mountain.
</item 27>

<item 28>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 28>

<item 29>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 29>

<item 30>
Georgian Soviet Socialist Republic
Georgia, formally the Georgian Soviet Socialist Republic (Georgian SSR; ; ), was one of the republics of the Soviet Union from its inception in 1922 to its
breakup in 1991. Coterminous with the present-day republic of Georgia, it was based on the traditional territory of Georgia, which had existed as a series of
independent states in the Caucasus prior to annexation by the Russian Empire in 1801. Independent again as the Democratic Republic of Georgia in 1918, it was
annexed by Soviet forces, who invaded it in 1921. The Georgian SSR was subsequently formed, though from 1922 until 1936 it was a part of the Transcaucasian
Socialist Federative Soviet Republic, which existed as a union republic within the USSR. From November 18, 1989, the Georgian SSR declared its sovereignty over
Soviet laws. The republic was renamed the Republic of Georgia on November 14, 1990, and subsequently became independent before the dissolution of the Soviet
Union on April 9, 1991, whereupon each former SSR became a sovereign state.
</item 30>

<item 31>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 31>

<item 32>
Jacksonville, Florida
Jacksonville is the largest city by population in the U.S. state of Florida, and the largest city by area in the contiguous United States. It is the county seat
of Duval County, with which the city government consolidated in 1968. Consolidation gave Jacksonville its great size and placed most of its metropolitan
population within the city limits; with an estimated population of 853,382 in 2014, it is the most populous city proper in Florida and the Southeast, and the
12th most populous in the United States. Jacksonville is the principal city in the Jacksonville metropolitan area, with a population of 1,345,596 in 2010.
</item 32>

<item 33>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 33>

<item 34>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 34>

<item 35>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 35>

<item 36>
Rawdon, Quebec
Rawdon is a municipality located on the Ouareau River in southwestern Quebec, Canada, about 60 kilometres north of Montreal. It is the seat for the Regional
County Municipality of Matawinie, in the Lanaudière region. Rawdon is part of the Joliette federal electoral district.
</item 36>

<item 37>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 37>

<item 38>
River Valley High School (Michigan)
River Valley High School is the high school for the River Valley School District located in Three Oaks, Michigan, United States. River Valley High School houses
grades 6-12.
</item 38>

<item 39>
Rochester Community Schools (Michigan)
Rochester Community Schools District serves Rochester, the majority of both Oakland Township, and Rochester Hills, as well as parts of Orion Township and Auburn
Hills in northeast Oakland County and parts of Shelby Township and Washington Township in northwest Macomb County, in the U.S. state of Michigan. It currently
has upwards of 14,500 students in 21 buildings, all located in Rochester Hills and Oakland Township, Michigan. The Administration Center is located in the city
of Rochester.
</item 39>

<item 40>
Savannah, Georgia
Savannah (/ səˈvænə /) is the oldest city in the U.S. state of Georgia and is the county seat of Chatham County. Established in 1733 on the Savannah River, the
city of Savannah became the British colonial capital of the Province of Georgia and later the first state capital of Georgia. A strategic port city in the
American Revolution and during the American Civil War, Savannah is today an industrial center and an important Atlantic seaport. It is Georgia's fifth - largest
city and third - largest metropolitan area.
</item 40>

<item 41>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 41>

<item 42>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 42>

<item 43>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 43>

<item 44>
Redenção, Ceará
Redenção is a municipality in the state of Ceará, in the Northeast region of Brazil. located 55 km away from Fortaleza, the capital of the state. Redenção in
Portuguese means redemption, and the city has this name because it was the first city in Brazil that abolished its slaves.
</item 44>

<item 45>
New York City
In 2014, the city had an estimated population density of 27,858 people per square mile (10,756/km²), rendering it the most densely populated of all
municipalities housing over 100,000 residents in the United States; however, several small cities (of fewer than 100,000) in adjacent Hudson County, New Jersey
are more dense overall, as per the 2000 Census. Geographically co-extensive with New York County, the borough of Manhattan's population density of 71,672 people
per square mile (27,673/km²) makes it the highest of any county in the United States and higher than the density of any individual American city.
</item 45>

<item 46>
Jackson Township, Randolph County, Indiana
Jackson Township is one of eleven townships in Randolph County, Indiana, United States. As of the 2010 census, its population was 619 and it contained 250
housing units.
</item 46>

<item 47>
North Abington Township, Lackawanna County, Pennsylvania
North Abington Township is a township in Lackawanna County, Pennsylvania, United States. It is located approximately north of Scranton, Pennsylvania, and is
located in the growing suburban area known as the "Abingtons". North Abington is also approximately north of Clarks Summit and borders Waverly Township and
Dalton Borough to the south, as well as Benton Township to the north. The population was 703 at the 2010 census.
</item 47>

<item 48>
Stoney Creek Township, Henry County, Indiana
Stoney Creek Township is one of thirteen townships in Henry County, Indiana, United States. As of the 2010 census, its population was 817 and it contained 348
housing units.
</item 48>

<item 49>
Green Township, Randolph County, Indiana
Green Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 957 and it contained 404 housing units.
</item 49>

<item 50>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 50>

<item 51>
North East Side (Denver)
The North East Side (Denver), is a region/area located in both Denver County and Adams County. The neighborhoods located within Denver's north east side are
Elyria-Swansea, Commerce City, and Derby. As of the 2007 Denver Piton Foundation and the United States Census Bureau, the region/area had a total population of
53,541 people.
</item 51>

<item 52>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 52>

<item 53>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 53>

<item 54>
Correll, Minnesota
Correll is a city in Big Stone County, Minnesota, United States. The population was 34 at the 2010 census. Correll was likely named for a railroad official.
</item 54>

<item 55>
Franklinton Elementary School (North Carolina)
Franklinton Elementary School is a public school for primary education located in Franklinton, North Carolina, United States. The multi-building complex was
originally known as B.F. Person-Albion High School, which had educated African-American students, before schools were fully integrated in 1969. This school
currently serves pre-kindergarten through 5th grade for students residing in the Franklinton area.
</item 55>

<item 56>
Hertfordshire
Hertfordshire is the county immediately north of London and is part of the East of England region, a mainly statistical unit. A significant minority of the
population across all districts are City of London commuters. To the east is Essex, to the west is Buckinghamshire and to the north are Bedfordshire and
Cambridgeshire.
</item 56>

<item 57>
Legend High School
Legend High School is a public high school in Douglas County School District RE-1. It is the first high school to be located within the city limits of Parker,
Colorado, United States since Parker High School was closed in 1958.
</item 57>

<item 58>
Narraguagus Jr/Sr High School
Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia,
Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows
through the towns of Cherryfield and Milbridge.
</item 58>

<item 59>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 59>

<item 60>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 60>

<item 61>
Drexel Heights, Arizona
Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
</item 61>

<item 62>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 62>

<item 63>
Washington State Prison
Washington State Prison is located in Davisboro in Washington County, Georgia. It is a facility for a maximum of 1548 adult male inmates at minimum and medium
security. It is a part of the Georgia Department of Corrections.
</item 63>

<item 64>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 64>

<item 65>
North Carolina
Elementary and secondary public schools are overseen by the North Carolina Department of Public Instruction. The North Carolina Superintendent of Public
Instruction is the secretary of the North Carolina State Board of Education, but the board, rather than the superintendent, holds most of the legal authority
for making public education policy. In 2009, the board's chairman also became the "chief executive officer" for the state's school system. North Carolina has
115 public school systems, each of which is overseen by a local school board. A county may have one or more systems within it. The largest school systems in
North Carolina are the Wake County Public School System, Charlotte-Mecklenburg Schools, Guilford County Schools, Winston-Salem/Forsyth County Schools, and
Cumberland County Schools. In total there are 2,425 public schools in the state, including 99 charter schools. North Carolina Schools were segregated until the
Brown v. Board of Education trial and the release of the Pearsall Plan.
</item 65>

<item 66>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 66>

<item 67>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 67>

<item 68>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 68>

<item 69>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 69>

<item 70>
Cleveland, North Carolina
Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
</item 70>

<item 71>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 71>

<item 72>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 72>

<item 73>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 73>

<item 74>
Central Prison
Central Prison is a prison operated by the North Carolina Department of Correction (NCDOC) in Raleigh, North Carolina. The prison, west of Downtown Raleigh, is
on of land and is bounded by a double wire fence with a razor ribbon on top. NCDOC describes the original building as "castle-like."
</item 74>

<item 75>
Amman Governorate
The Amman Governorate has the largest population of the 12 governorates of Jordan. It borders Zarqa Governorate to the north and north east, the governorates of
Balqa and Madaba to the west, Karak and Ma'an governorates to the south. It also shares an international border with Saudi Arabia from the east.
</item 75>

<item 76>
North Point Mall
North Point Mall is a shopping mall, located in Alpharetta, Georgia (an affluent suburb of Atlanta). The mall opened on October 20, 1993 as one of the largest
shopping malls in the country. The mall was the second final property built by Homart Development Company. As of 2018, North Point Mall is one of Atlanta's most
popular malls.
</item 76>

<item 77>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 77>

<item 78>
Jonathan Alder High School
Jonathan Alder High School is an NCA accredited public high school located in Plain City, Ohio. It is the only high school in the Jonathan Alder Local School
District. The school, as well as the district, are named after Jonathan Alder, the first white settler in Madison County.
</item 78>

<item 79>
Richmond, Virginia
The Richmond area also has two railroad stations served by Amtrak. Each station receives regular service from north of Richmond including Washington, D.C.,
Philadelphia, and New York. The suburban Staples Mill Road Station is located on a major north-south freight line and receives all service to and from all
points south including, Raleigh, Durham, Savannah, Newport News, Williamsburg and Florida. Richmond's only railway station located within the city limits, the
historic Main Street Station, was renovated in 2004. As of 2010, the station only receives trains headed to and from Newport News and Williamsburg due to track
layout. As a result, the Staples Mill Road station receives more trains and serves more passengers overall.
</item 79>

<item 80>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 80>

<item 81>
Stoney Creek Township, Randolph County, Indiana
Stoney Creek Township is one of eleven townships in Randolph County, Indiana. As of the 2010 census, its population was 990 and it contained 425 housing units.
</item 81>

<item 82>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 82>

<item 83>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 83>

<item 84>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 84>

<item 85>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 85>

<item 86>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 86>

<item 87>
Glasgow, Delaware
Glasgow is a census-designated place (CDP) in New Castle County, Delaware, United States. The population was 14,303 at the 2010 census.
</item 87>

<item 88>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 88>

<item 89>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 89>

<item 90>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 90>

<item 91>
Cloverleaf High School
Cloverleaf High School is a public high school located in Westfield Township, between the villages of Lodi and Westfield Center in Medina County, Ohio, United
States. It is the only high school in the Cloverleaf Local School District.
</item 91>

<item 92>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 92>

<item 93>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 93>

<item 94>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 94>

<item 95>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 95>

<item 96>
Darlington County, South Carolina
Darlington County is a county in the U.S. state of South Carolina. As of 2016, its estimated population was 67,234. Its county seat is Darlington. Hartsville is
the largest city in the county. Darlington County is home to the Darlington Raceway, which hosts the annual NASCAR Southern 500. Darlington County is also home
to Coker College in Hartsville. Darlington County was named by an act in March 1785.
</item 96>

<item 97>
Decatur Mall
Decatur Mall (formerly Beltline Mall, River Oaks Center, and Colonial Mall Decatur) is a regional shopping mall located southwest of downtown Decatur, Alabama
on State Route 67. The mall is owned and managed by Hull Property Group. It is the only mall in the Decatur Metropolitan Area. Anchor stores include Belk and
Electronic Express. The mall also features a Chuck E. Cheese's.
</item 97>

<item 98>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 98>

<item 99>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 99>

<item 100>
Ramapo, New York
Ramapo is a town in Rockland County, New York, United States. It was originally formed as New Hampstead, in 1791, and became Ramapo in 1828. It shares its name
with the Ramapo River. As of the 2010 census, Ramapo had a total population of 126,595. If Ramapo were incorporated as a city, it would be the sixth-largest
city in the state of New York.
</item 100>
=== END ITEM id=51fcab60e8873446 ===

=== ITEM id=75a02f17b4859796 ===
Gold sentences and facts:
Sentence 0: Dourkhan a small town in Gilgit–Baltistan, Pakistan, 1 km from Ali Abad. Dourkhan village is a residential area consisting of about 150 houses(Increasing). A middle school run by the education department of Gilgit–Baltistan is located in Dourkhan, and in 2012 an Air Foundation School system campus was also established. The civil session court of Hunza–Nagar District is also located in Dourkhan, as are offices of PWD and XEN.
  Fact 0.0: Dourkhan is a small town in Gilgit-Baltistan, Pakistan.
  Fact 0.1: Dourkhan is 1 km from Ali Abad.
  Fact 0.2: Dourkhan village is a residential area.
  Fact 0.3: Dourkhan village consists of about 150 houses.
  Fact 0.4: The number of houses in Dourkhan village is increasing.
  Fact 0.5: A middle school run by the education department of Gilgit-Baltistan is located in Dourkhan.
  Fact 0.6: In 2012, an Air Foundation School system campus was established in Dourkhan.
  Fact 0.7: The civil session court of Hunza-Nagar District is located in Dourkhan.
  Fact 0.8: Offices of PWD are located in Dourkhan.
  Fact 0.9: Offices of XEN are located in Dourkhan.
Sentence 1: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 1.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu.
  Fact 1.1: Sindhu means a large body of water, covering river and ocean.
  Fact 1.2: Sindhu was used as the name of the Indus river.
  Fact 1.3: Sindhu also referred to the Indus river's tributaries.
  Fact 1.4: Gavin Flood states that the actual term 'hindu' first occurs as a Persian geographical term for the people who lived beyond the river Indus.
  Fact 1.5: The term 'hindu' first occurs in the 6th-century BCE inscription of Darius I.
  Fact 1.6: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta.
  Fact 1.7: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India.
  Fact 1.8: The people of India were referred to as Hinduvān (Hindus) in the 8th-century text Chachnama.
  Fact 1.9: Hindavī was used as the adjective for Indian in the 8th-century text Chachnama.
  Fact 1.10: The term 'Hindu' in these ancient records is an ethno-geographical term.
  Fact 1.11: The term 'Hindu' in these ancient records did not refer to a religion.
  Fact 1.12: The Arabic equivalent Al-Hind likewise referred to the country of India.
Sentence 2: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 2.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 2.1: Mountbatten replied that on this question he would give complete assurance.
  Fact 2.2: Mountbatten said he would see to it that there was no bloodshed and riot.
  Fact 2.3: Mountbatten said he was a soldier and not a civilian.
  Fact 2.4: Mountbatten said that once partition was accepted in principle, he would issue orders to see there were no communal disturbances anywhere in the country.
  Fact 2.5: Mountbatten said that if there were the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud.
  Fact 2.6: Jagmohan stated that this and what followed shows the 'glaring' 'failure of the government machinery'.
  Fact 2.7: On 3 June 1947, the Congress Working Committee accepted the partition plan.
  Fact 2.8: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 2.9: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 2.10: Gandhi observed maun vrat (day of silence).
  Fact 2.11: Mountbatten visited Gandhi and said he hoped Gandhi would not oppose the partition.
  Fact 2.12: Gandhi replied: 'Have I ever opposed you?'
  Fact 2.13: The border between India and Pakistan within British India (the Radcliffe Line) was determined by a British Government-commissioned report.
  Fact 2.14: The Radcliffe report was prepared under the chairmanship of Sir Cyril Radcliffe, a London barrister.
  Fact 2.15: Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan.
  Fact 2.16: East Pakistan and West Pakistan were separated geographically by India.
  Fact 2.17: India was formed out of the majority Hindu regions of British India.
  Fact 2.18: Pakistan was formed from the majority Muslim areas.

Retrieved items:
<item 1>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 1>

<item 2>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 2>

<item 3>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 3>

<item 4>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 4>

<item 5>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 5>

<item 6>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 6>

<item 7>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 7>

<item 8>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 8>

<item 9>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 9>

<item 10>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 10>
=== END ITEM id=75a02f17b4859796 ===

=== ITEM id=059196e296d9aae4 ===
Gold sentences and facts:
Sentence 0: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 0.0: The Warsaw Treaty's organization was two-fold.
  Fact 0.1: The Political Consultative Committee of the Warsaw Treaty handled political matters.
  Fact 0.2: The Combined Command of Pact Armed Forces of the Warsaw Treaty controlled the assigned multi-national forces.
  Fact 0.3: The Warsaw Treaty organization had headquarters in Warsaw, Poland.
  Fact 0.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 0.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 0.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 0.7: Although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
Sentence 1: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 1.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 1.1: Each new monarch typically conceded the Polish nobility further privileges.
  Fact 1.2: These privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 1.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 1.4: The king of Poland was elected by all interested members of hereditary nobility.
  Fact 1.5: Poland was considered to be the property of the hereditary nobility, not of the king or the ruling dynasty.
  Fact 1.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 1.7: The old royal dynasty was first the Piasts, then the Jagiellons.
  Fact 1.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 2: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941 after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
  Fact 2.0: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states such as British India.
  Fact 2.1: Within days of the start of the war, the independent Dominions of the British Commonwealth joined the Allies: Australia, Canada, New Zealand and South Africa.
  Fact 2.2: After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies.
  Fact 2.3: The Soviet Union first cooperated with Germany in invading Poland while remaining neutral in the Allied-Axis conflict.
  Fact 2.4: The Soviet Union joined the Allies in June 1941 after being invaded by Germany.
  Fact 2.5: The United States provided war materiel and money to the Allies all along.
  Fact 2.6: The United States officially joined the Allies in December 1941 after the Japanese attack on Pearl Harbor.
  Fact 2.7: China had been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937.
  Fact 2.8: China officially joined the Allies in 1941.

Retrieved items:
<item 1>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 1>

<item 2>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 2>

<item 3>
Allies of World War II
The Allies of World War II, called the United Nations from the 1 January 1942 declaration, were the countries that together opposed the Axis powers during the
Second World War (1939 -- 1945). The Allies promoted the alliance as seeking to stop German, Japanese and Italian aggression.
</item 3>

<item 4>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 4>

<item 5>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 5>

<item 6>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 6>

<item 7>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 7>

<item 8>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 8>

<item 9>
Molotov–Ribbentrop Pact
In an effort to demonstrate peaceful intentions toward Germany, on 13 April 1941, the Soviets signed a neutrality pact with Axis power Japan. While Stalin had
little faith in Japan's commitment to neutrality, he felt that the pact was important for its political symbolism, to reinforce a public affection for Germany.
Stalin felt that there was a growing split in German circles about whether Germany should initiate a war with the Soviet Union. Stalin did not know that Hitler
had been secretly discussing an invasion of the Soviet Union since summer 1940, and that Hitler had ordered his military in late 1940 to prepare for war in the
east regardless of the parties' talks of a potential Soviet entry as a fourth Axis Power.
</item 9>

<item 10>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 10>
=== END ITEM id=059196e296d9aae4 ===
