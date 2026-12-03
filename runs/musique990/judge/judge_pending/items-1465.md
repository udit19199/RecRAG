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

=== ITEM id=809c94939269501a ===
Gold sentences and facts:
Sentence 0: Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
  Fact 0.0: Fair Oaks is bounded on the south side by the American River and Rancho Cordova.
  Fact 0.1: Fair Oaks is bounded on the north side by the city of Citrus Heights.
  Fact 0.2: Fair Oaks is bounded on the west side by Carmichael.
  Fact 0.3: Fair Oaks is bounded on the east side by Orangevale and Folsom.
  Fact 0.4: Fair Oaks has a mix of suburban and semi-rural neighborhoods.
Sentence 1: Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18, 2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
  Fact 1.0: Bella Vista High School is a public high school in Fair Oaks, California.
  Fact 1.1: Bella Vista High School is a member of the San Juan Unified School District.
  Fact 1.2: In 2003, the California Department of Education's School Recognition Program honored Bella Vista High School as a 'California Distinguished School'.
  Fact 1.3: Bella Vista High School was the only school in Sacramento County to receive this honor in 2003.
  Fact 1.4: In 2009, Bella Vista High School received the same recognition again from the California Department of Education.
  Fact 1.5: On November 18, 2010, Bella Vista High School celebrated its 50th anniversary with a special presentation for all past and current students.
  Fact 1.6: The 50th anniversary presentation included a guided tour of the school spotlighting where changes have been made throughout the campus.
  Fact 1.7: Bella Vista High School was founded in 1960.

Retrieved items:
<item 1>
Brooklyn College
Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
</item 1>

<item 2>
Bondary
Bondary is a village in the administrative district of Gmina Michałowo, within Białystok County, Podlaskie Voivodeship, in north-eastern Poland, close to the
border with Belarus. It lies approximately south-east of Michałowo and south-east of the regional capital Białystok.
</item 2>

<item 3>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 3>

<item 4>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 4>

<item 5>
Fenton High School (Illinois)
Fenton High School, or FHS, is a public four-year high school located in Bensenville, Illinois, located on the western border of Chicago, Illinois, in the
United States. It is the only school in Community High School District 100.
</item 5>

<item 6>
Mount Olive, Bradley County, Arkansas
Mount Olive is an unincorporated community in Bradley County, Arkansas, United States. It is the location of (or is the nearest community to) Mt. Olive
Rosenwald School, which is located on Bradley Rd. 45 and is listed on the National Register of Historic Places.
</item 6>

<item 7>
Clear Springs, Texas
Clear Springs is a historic settlement in Guadalupe County, Texas, United States. It is part of the San Antonio Metropolitan Statistical Area. It shares its
name with the nearby Clear Springs Air Force Base.
</item 7>

<item 8>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 8>

<item 9>
Pulaski High School
Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and
Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
</item 9>

<item 10>
Bowie Independent School District
The Bowie Independent School District is a public school district based in Bowie, Texas (USA). Located in Montague County, the district also serves the city of
Sunset. Small portions of the district extend into Jack and Clay counties.
</item 10>

<item 11>
Bayview, Humboldt County, California
Bayview (also, Bay View) is a census-designated place (CDP) located adjacent to the City of Eureka in Humboldt County, California, United States. The population
was 2,510 at the 2010 census, up from 2,359 at the 2000 census. Many locals consider this area as part of "Pine Hill."
</item 11>

<item 12>
Arkansas Highway 242
Arkansas Highway 242 (AR 242, Hwy. 242) is an east–west state highway in Phillips County, Arkansas. The route of runs from Highway 44 near Helena-West Helena
north through the city and through the St. Francis National Forest to Highway 1 near Lexa. A segment of the route is part of the Mississippi River Trail,
essentially a bicycle-friendly version of the Great River Road.
</item 12>

<item 13>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 13>

<item 14>
Narraguagus Jr/Sr High School
Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia,
Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows
through the towns of Cherryfield and Milbridge.
</item 14>

<item 15>
Farragut High School
Farragut High School, located at 11237 Kingston Pike, serves as a high school in Farragut, a suburb of Knoxville, Tennessee. Knox County Schools, the unified
Knox County, Tennessee school district, operates the school.
</item 15>

<item 16>
Hillcrest High School (Springfield, Missouri)
Hillcrest High School is a high school located at 3319 N. Grant Avenue in Springfield, Missouri. Hillcrest High School is one of five public high schools in
Springfield Public Schools. It is located in the north part of Springfield. It was opened in 1958. As of 2015, there was an enrollment of 1,054 students, making
it the smallest of the five public high schools in Springfield.
</item 16>

<item 17>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 17>

<item 18>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 18>

<item 19>
Eureka Springs High School
Eureka Springs High School is a public secondary school for students in grades nine through twelve located in Eureka Springs, Arkansas, United States. It is one
of three public high schools located in Carroll County and the sole high school administered by the Eureka Springs School District.
</item 19>

<item 20>
Waukee High School
Waukee High School (also known as Waukee Senior High School) is a three-year public high school in Waukee, Iowa, United States. The school hosts grades 10-12.
It is run by the Waukee Community School District. Freshmen attend one of two separate 8/9 schools, Prairieview or Timberline.
</item 20>

<item 21>
Legend High School
Legend High School is a public high school in Douglas County School District RE-1. It is the first high school to be located within the city limits of Parker,
Colorado, United States since Parker High School was closed in 1958.
</item 21>

<item 22>
Arlington, Texas
According to the U.S. Census Bureau's estimate, the city had a population of 396,394 in 2017, making it the second-largest city in the county (after Fort Worth)
and the third-largest in the metropolitan area. Arlington is the forty-eighth-most populous city in the United States, the seventh-most populous city in the
state of Texas, and the largest city in the state that is not a county seat.
</item 22>

<item 23>
Hadashville, Manitoba
Hadashville is a small community in eastern Manitoba, Canada. It is located about 100 kilometres east of Winnipeg on Highway 11, 2 miles north of the
Trans-Canada Highway. Hadashville is located in the Whitemouth River watershed north of the Sandilands Provincial Forest. Administratively, it is part of the
Rural Municipality of Reynolds. It has sandy soil, many farms, and is surrounded by the boreal forest. This Whitemouth River area is very close to the western
edge of the Canadian Shield, and just north of the United States border.
</item 23>

<item 24>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 24>

<item 25>
Hillsboro, Wisconsin
Hillsboro is a city in Vernon County, Wisconsin, United States. The population was 1,417 at the 2010 census. The city is located within the Town of Hillsboro.
Hillsboro is known as the Czech Capital of Wisconsin.
</item 25>

<item 26>
Beauclaire-Vreeland House
Beauclaire-Vreeland House is located in Bergenfield, Bergen County, New Jersey, United States. The house was added to the National Register of Historic Places
on January 9, 1983.
</item 26>

<item 27>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 27>

<item 28>
Villa District
The Villa District, also known as Villa Historic District, () is a historic district in Chicago, Illinois, United States. It is located on Chicago's Northwest
Side within the community area of Irving Park. Its borders are along Pulaski Road to the west, the Union Pacific/Northwest rail line to the north, Hamlin Avenue
to the east, and Addison Street to the south. Located directly north of the Wacławowo area of Avondale, the Villa District is serviced by the Blue Line's
Addison street station.
</item 28>

<item 29>
J. Percy Page High School
J. Percy Page High School is a high school located in Edmonton, Alberta, Canada in the southern neighbourhood of Mill Woods. It borders the Catholic High School
of Holy Trinity, and the multi-recreational Mill Woods Park. The school offers many opportunities for students including an Advanced Placement (AP) program, CTS
courses and a Registered Apprenticeship Program (R.A.P.).
</item 29>

<item 30>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 30>

<item 31>
Bayville, New Jersey
Bayville is an unincorporated community located within Berkeley Township in Ocean County, New Jersey, United States. The area is served as United States Postal
Service ZIP Code 08721. As of the 2010 United States Census, the population for ZIP Code Tabulation Area (ZCTA) 08721 was 20,512. Central Regional High School
is the local high school for the area.
</item 31>

<item 32>
Cloverleaf High School
Cloverleaf High School is a public high school located in Westfield Township, between the villages of Lodi and Westfield Center in Medina County, Ohio, United
States. It is the only high school in the Cloverleaf Local School District.
</item 32>

<item 33>
Gallaratese
Gallaratese is a district ("quartiere") of Milan, Italy, part of the Zone 8 administrative division of the city. It is located about 7 km north-west of the city
centre. It borders on the "comune" of Pero to the north and on the districts of Trenno to the west and Lampugnano to the south; to the east, its ideal border is
the eponymous street, which in turn is named after Gallarate, the town it leads to.
</item 33>

<item 34>
River Valley High School (Michigan)
River Valley High School is the high school for the River Valley School District located in Three Oaks, Michigan, United States. River Valley High School houses
grades 6-12.
</item 34>

<item 35>
Fort Vancouver High School
Fort Vancouver High School, known as FVHS, is a public high school located in Vancouver, Washington. It is named after Fort Vancouver, an early trading outpost
(now restored and located near the banks of the Columbia River, a few miles from where the school is located). The FVHS symbol is the Trapper, in reference to
the fur trade in the early 19th century by such groups as Hudson's Bay Company "voyageurs."
</item 35>

<item 36>
Battle Range
The Battle Range is a subrange of the Selkirk Mountains of the Columbia Mountains in southeastern British Columbia, Canada, located between Incomappleux River
and Duncan River south of Battle Brook.
</item 36>

<item 37>
Shire of Taringa
The Shire of Taringa is a former local government area of Queensland, Australia, located in western Brisbane. Its administrative centre was Taringa (now a
suburb of City of Brisbane). It existed from 1890 to 1925.
</item 37>

<item 38>
Chickasaw, Louisville
Chickasaw is a neighborhood in Louisville, Kentucky, USA. Its boundaries are West Broadway, 34th Street, Hale Avenue and Chickasaw Park.
</item 38>

<item 39>
Buena Vista High School (Texas)
Buena Vista High School or Buena Vista School is a public high school located in Imperial, Texas (USA) and classified as a 1A school by the UIL. It is part of
the Buena Vista Independent School District located in extreme north central Pecos County. In 2015, the school was rated "Met Standard" by the Texas Education
Agency.
</item 39>

<item 40>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 40>

<item 41>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 41>

<item 42>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 42>

<item 43>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 43>

<item 44>
Golden Valley, Nevada
Golden Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 1,556 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010, it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 44>

<item 45>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 45>

<item 46>
Maria Carrillo High School
Maria Carrillo High School is a public high school located in Santa Rosa, California, United States. It is managed by the Santa Rosa City Schools district. It
opened in 1996 and is located in the Rincon Valley neighborhood of Santa Rosa.
</item 46>

<item 47>
Wichita Northeast Magnet High School
Wichita Northeast Magnet High School, known locally as Northeast, is a magnet high school for the Wichita School District and is located in Bel Aire, Kansas,
United States. Wichita Northeast Magnet High School was the first magnet high school in Kansas. The magnet areas at Northeast include visual arts, science, and
law. Students are also exposed to mathematics and language arts. Since it is a magnet school, there is no district boundary placed by the school district,
meaning any high school age student within the Wichita city limits, can attend the school without requiring a special transfer, they still, however, are
required to apply for the school, then students are selected at random to attend.
</item 47>

<item 48>
Fullerton Union High School
Fullerton Union High School is a public high school located in the Orange County, California city of Fullerton, United States operated by the Fullerton Joint
Union High School District.
</item 48>

<item 49>
Mount Bosworth
Mount Bosworth is located in the Canadian Rockies on the border of Alberta and British Columbia. The mountain is situated immediately northwest of Kicking Horse
Pass and straddles the shared border of Banff National Park with Yoho National Park. It was named in 1903 after George Morris Bosworth, an executive and
long-time employee of the Canadian Pacific Railway.
</item 49>

<item 50>
Victoria, Texas
Victoria is located 30 miles inland from the Gulf of Mexico. It is a regional hub for a seven - county area known as the ``Golden Crescent '', and serves a
retail trade area of over 250,000 people. Victoria is known as`` The Crossroads'' because of its location within a two - hour drive of Corpus Christi, Houston,
San Antonio, and Austin.
</item 50>

<item 51>
Troy Independent School District
Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities
of Pendleton, Belfalls, and Oenaville.
</item 51>

<item 52>
Beaver Dam High School (Wisconsin)
Beaver Dam High School is a public high school located in Beaver Dam, Wisconsin. It is a part of the Beaver Dam Unified School District. it had an enrollment of
1,045 students. Its mascot is the Golden Beaver.
</item 52>

<item 53>
Bloomingdale, Florida
Bloomingdale is an unincorporated census-designated place in Hillsborough County, Florida, United States. The population was 22,711 at the 2010 census. The ZIP
Codes serving the community are 33511 (which is addressed to Brandon) and 33596 (which is addressed to Valrico).
</item 53>

<item 54>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 54>

<item 55>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 55>

<item 56>
Virginia, Lempira
Virginia is located in Lempira Honduras and shares a border with El Salvador. Many Virginians travel to El Salvador to do their shopping, because the Honduran
cities are far away from Virginia.
</item 56>

<item 57>
Miramar, Tamaulipas
Miramar is a city near the southeastern tip of the state of Tamaulipas in Mexico. It is the largest city in the municipality of Altamira and third largest of
the Tampico Metropolitan Area. The city had a 2010 census population of 118,614, the seventh-largest community in the state, having passed Río Bravo since the
previous census.
</item 57>

<item 58>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 58>

<item 59>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 59>

<item 60>
Fair Oaks, California
Fair Oaks is bounded on the south side by the American River, and Rancho Cordova, on the north side by the city of Citrus Heights, on the west side by
Carmichael, and the east side by Orangevale and Folsom. Fair Oaks has a mix of suburban and semi-rural neighborhoods.
</item 60>

<item 61>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 61>

<item 62>
The Bronx
Like other neighborhoods in New York City, the South Bronx has no official boundaries. The name has been used to represent poverty in the Bronx and applied to
progressively more northern places so that by the 2000s Fordham Road was often used as a northern limit. The Bronx River more consistently forms an eastern
boundary. The South Bronx has many high-density apartment buildings, low income public housing complexes, and multi-unit homes. The South Bronx is home to the
Bronx County Courthouse, Borough Hall, and other government buildings, as well as Yankee Stadium. The Cross Bronx Expressway bisects it, east to west. The South
Bronx has some of the poorest neighborhoods in the country, as well as very high crime areas.
</item 62>

<item 63>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 63>

<item 64>
Pleasant Hill, Saline County, Arkansas
Pleasant Hill is an unincorporated community in Saline County, Arkansas, United States. Pleasant Hill is north of Benton. The Pleasant Hill Methodist Church,
which is listed on the National Register of Historic Places, is located in Pleasant Hill. Pleasant Hill was established before the Civil War as an agricultural
community. The church has historically served as a community center and hosts a community reunion on the third Sunday of July each year.
</item 64>

<item 65>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 65>

<item 66>
Sa-Hali Secondary School
Sa-Hali Secondary School is a public high school in Kamloops, British Columbia, Canada. It is a part of School District 73 Kamloops/Thompson. Sa-Hali serves
grades 8-12 and it operates on a two semester system.
</item 66>

<item 67>
Oak Lawn, Illinois
Oak Lawn is a suburb of Chicago, located southwest of the city. It shares borders with the city in two areas, but is surrounded mostly by other suburbs.
</item 67>

<item 68>
Abbott High School
Abbott High School is a public high school located in Abbott, Texas (USA) and classified as a 1A school by the UIL. It is part of the Abbott Independent School
District located in southern Hill County. In 2015, the school was rated "Met Standard" by the Texas Education Agency.
</item 68>

<item 69>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 69>

<item 70>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 70>

<item 71>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 71>

<item 72>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 72>

<item 73>
Little Village Lawndale High School Campus
Little Village Lawndale High School Campus is a public high school located in the South Lawndale neighborhood of Chicago, Illinois. The campus contains four
autonomous small schools with some shared facilities. LVLHS has a unique campus design that reflects its original inception from a hunger strike in 2001. In
2001, 14 parents and grandparents staged a 19-day hunger strike to urge politicians to fulfill promises to build a high school in the child and adolescent dense
Little Village neighborhood.
</item 73>

<item 74>
Maquoketa Community High School
Maquoketa Community High School is a public high school in Maquoketa, Iowa, United States. It is located at 600 Washington, Maquoketa, Iowa.
</item 74>

<item 75>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 75>

<item 76>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 76>

<item 77>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 77>

<item 78>
Washington University in St. Louis
Washington University's North Campus and West Campus principally house administrative functions that are not student focused. North Campus lies in St. Louis
City near the Delmar Loop. The University acquired the building and adjacent property in 2004, formerly home to the Angelica Uniform Factory. Several University
administrative departments are located at the North Campus location, including offices for Quadrangle Housing, Accounting and Treasury Services, Parking and
Transportation Services, Army ROTC, and Network Technology Services. The North Campus location also provides off-site storage space for the Performing Arts
Department. Renovations are still ongoing; recent additions to the North Campus space include a small eatery operated by Bon Appétit Management Company, the
University's on-campus food provider, completed during spring semester 2007, as well as the Family Learning Center, operated by Bright Horizons and opened in
September 2010.
</item 78>

<item 79>
Belview, Virginia
Belview is a census-designated place in Montgomery County, Virginia, just southeast of Radford Army Ammunition Plant. The population as of the 2010 Census was
891.
</item 79>

<item 80>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 80>

<item 81>
Firvale
Firvale is a community in the Bella Coola Valley of the Central Coast region of British Columbia, Canada, located at the confluence of Burnt Bridge Creek and
the Bella Coola River, northeast of the valley's main community of Bella Coola.
</item 81>

<item 82>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 82>

<item 83>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 83>

<item 84>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 84>

<item 85>
Wittenberg (district)
Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of
Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
</item 85>

<item 86>
Tamborine Mountain State High School
Tamborine Mountain State High School (TMSHS) is a co-educational, state secondary school located on Tamborine Mountain, Queensland, Australia. Education
Queensland has implemented an enrollment catchment area for Tamborine Mountain State High School.
</item 86>

<item 87>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 87>

<item 88>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 88>

<item 89>
Deception Bay State High School
Deception Bay State High School is a co-educational, state run high school located in Deception Bay, Queensland, Australia. The School services the Deception
Bay area's high school students- years 7 to 12.
</item 89>

<item 90>
Valley City State University
Valley City State University (VCSU) is an institution of higher learning in Valley City, North Dakota, United States, part of the eleven-member North Dakota
University System.
</item 90>

<item 91>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 91>

<item 92>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 92>

<item 93>
Aurora, Waushara County, Wisconsin
Aurora is a town in Waushara County, Wisconsin, United States. The population was 971 at the 2000 census. The unincorporated community of Auroraville is located
in the town, and the city of Berlin is adjacent to the town.
</item 93>

<item 94>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 94>

<item 95>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 95>

<item 96>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 96>

<item 97>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 97>

<item 98>
Bijuesca
Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 109
inhabitants.
</item 98>

<item 99>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 99>

<item 100>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 100>
=== END ITEM id=809c94939269501a ===

=== ITEM id=8e761accf9068ab9 ===
Gold sentences and facts:
Sentence 0: The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
  Fact 0.0: The flooding of the Nile (Arabic: eid wafa al-nayl) has been an important natural cycle in Egypt since ancient times.
  Fact 0.1: The flooding of the Nile is celebrated by Egyptians as an annual holiday for two weeks starting August 15.
  Fact 0.2: The annual holiday celebrating the flooding of the Nile is known as Wafaa El-Nil.
  Fact 0.3: The flooding of the Nile is also celebrated in the Coptic Church by ceremonially throwing a martyr's relic into the river.
  Fact 0.4: The Coptic name for this ceremony is The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba al-shahīd).
  Fact 0.5: Ancient Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
Sentence 1: With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.
  Fact 1.0: Egypt has over 90 million inhabitants.
  Fact 1.1: Egypt is the most populous country in North Africa and the Arab World.
  Fact 1.2: Egypt is the third-most populous country in Africa, after Nigeria and Ethiopia.
  Fact 1.3: Egypt is the fifteenth-most populous country in the world.
  Fact 1.4: The great majority of Egypt's people live near the banks of the Nile River, in an area of about 40,000 square kilometres (15,000 sq mi).
  Fact 1.5: The only arable land in Egypt is found in the area near the banks of the Nile River.
  Fact 1.6: The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely inhabited.
  Fact 1.7: About half of Egypt's residents live in urban areas.
  Fact 1.8: Most urban residents of Egypt are spread across the densely populated centres of greater Cairo, Alexandria and other major cities in the Nile Delta.

Retrieved items:
<item 1>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 1>

<item 2>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 2>

<item 3>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 3>

<item 4>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 4>

<item 5>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 5>

<item 6>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 6>

<item 7>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 7>

<item 8>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 8>

<item 9>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 9>

<item 10>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 10>
=== END ITEM id=8e761accf9068ab9 ===

=== ITEM id=56fb07081ef450f0 ===
Gold sentences and facts:
Sentence 0: The Hostafrancs metro station, on Barcelona Metro line L1, is located in the middle of the neighbourhood. The "Plaça d'Espanya", along with the Espanya metro and railway station, lies on the eastern edge of the neighbourhood. Barcelona's main Sants railway station is just outside the neighbourhood, to the north.
  Fact 0.0: The Hostafrancs metro station is on Barcelona Metro line L1.
  Fact 0.1: The Hostafrancs metro station is located in the middle of the neighbourhood.
  Fact 0.2: The 'Plaça d'Espanya', along with the Espanya metro and railway station, lies on the eastern edge of the neighbourhood.
  Fact 0.3: Barcelona's main Sants railway station is just outside the neighbourhood.
  Fact 0.4: Barcelona's main Sants railway station is to the north of the neighbourhood.
Sentence 1: Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats. They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the Florida Legislative Council on February 9, 1832.
  Fact 1.0: Spain ceded Florida to the British in 1763 after the French and Indian War.
  Fact 1.1: The British soon constructed the King's Road connecting St. Augustine to Georgia.
  Fact 1.2: The King's Road crossed the St. Johns River at a narrow point.
  Fact 1.3: The Seminole called the narrow crossing Wacca Pilatka.
  Fact 1.4: The British called the narrow crossing the Cow Ford or Cowford.
  Fact 1.5: These names ostensibly reflect the fact that cattle were brought across the river there.
  Fact 1.6: The British introduced the cultivation of sugar cane, indigo and fruits as well as the export of lumber.
  Fact 1.7: As a result, the northeastern Florida area prospered economically more than it had under the Spanish.
  Fact 1.8: Britain ceded control of the territory back to Spain in 1783, after its defeat in the American Revolutionary War.
  Fact 1.9: The settlement at the Cow Ford continued to grow.
  Fact 1.10: After Spain ceded the Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town.
  Fact 1.11: The American settlers laid out the streets and plats of the town.
  Fact 1.12: The American settlers named the town Jacksonville, after Andrew Jackson.
  Fact 1.13: Led by Isaiah D. Hart, residents wrote a charter for a town government.
  Fact 1.14: The Florida Legislative Council approved the charter on February 9, 1832.
Sentence 2: There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain: Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the Castilians, seen by one author as a re-enactment of the Spanish Civil War.
  Fact 2.0: There is often a fierce rivalry between the two strongest teams in a national league.
  Fact 2.1: This rivalry is particularly the case in La Liga.
  Fact 2.2: In La Liga, the game between Barcelona and Real Madrid is known as El Clásico.
  Fact 2.3: From the start of national competitions, the clubs were seen as representatives of two rival regions in Spain: Catalonia and Castile.
  Fact 2.4: From the start of national competitions, the clubs were seen as representatives of the two cities.
  Fact 2.5: The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and Castilians.
  Fact 2.6: One author saw the rivalry as a re-enactment of the Spanish Civil War.
Sentence 3: Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars and, when William Cornwallis assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars. He never commanded any fleet or naval station but did rise to the highest rank in the Navy.
  Fact 3.0: Nugent served in the naval brigade in the invasions of Martinique, Saint Lucia, and Guadaloupe during the French Revolutionary Wars.
  Fact 3.1: When William Cornwallis assumed command of the blockade of Brest, Nugent was selected to serve as his Captain of the Fleet during the Napoleonic Wars.
  Fact 3.2: Nugent never commanded any fleet or naval station.
  Fact 3.3: Nugent did rise to the highest rank in the Navy.

Retrieved items:
<item 1>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 25 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (15 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 1>

<item 2>
David Beckham
As the summer 2003 transfer window approached, Manchester United appeared keen to sell Beckham to Barcelona and the two clubs even announced that they reached a
deal for Beckham's transfer, but instead he joined reigning Spanish champions Real Madrid for €37 million on a four-year contract. Beckham was the latest
signing in the Galácticos era of global stars signed by club president Florentino Pérez every summer. The news came as a bitter blow to the newly elected
Barcelona president Joan Laporta, who based much of his presidential campaign on signing Beckham. Though announced in mid-June, the transfer was completed on 1
July 2003, making him the third Englishman to play for the club, after Laurie Cunningham and Steve McManaman. Following a successful medical on 2 July, Beckham
was unveiled in front of 500 accredited journalists from 25 countries at Real's basketball facility, where he was handed the famous white shirt by club legend
Alfredo Di Stéfano. Although Beckham had worn the number seven shirt for Manchester United and England, he was unable to wear it at Madrid as it was assigned to
club captain Raúl.
</item 2>

<item 3>
Battle of María
The Battle of María (15 June 1809) saw a small Spanish army led by Joaquín Blake y Joyes face an Imperial French corps under Louis Gabriel Suchet. After an
inconclusive contest earlier in the day, Suchet's cavalry made a decisive charge that resulted in a French victory. Though the Spanish right wing was crushed,
the rest of Blake's army got away in fairly good order after abandoning most of its artillery. María de Huerva is located southwest of Zaragoza, Spain. The
action occurred during the Peninsular War which was part of the larger struggle known as the Napoleonic Wars.
</item 3>

<item 4>
Real Madrid CF
Real Madrid Club de Fútbol (Spanish pronunciation: [reˈal maˈðɾið ˈkluβ ðe ˈfuðβol] (listen), meaning Royal Madrid Football Club), commonly referred to as Real
Madrid, is a Spanish professional football club based in Madrid.
</item 4>

<item 5>
List of UEFA club competition winners
Real Madrid hold the record for the most overall titles, with 22 followed by Milan's 17 titles. Spanish teams hold the record for the most wins in each of the
three main UEFA club competitions: Real Madrid, with thirteen European Cup / UEFA Champions League titles; Sevilla, with five UEFA Cup / UEFA Europa League
titles; and Barcelona, with four Cup Winners' Cup titles. Milan share the most Super Cup wins (five) with Barcelona, and the most Intercontinental Cup wins
(three) with Real Madrid. German clubs Hamburg, Schalke 04 and Stuttgart, and Spanish club Villarreal are the record holders by titles won in the UEFA Intertoto
Cup (twice each).
</item 5>

<item 6>
Hostafrancs
The Hostafrancs metro station, on Barcelona Metro line L1, is located in the middle of the neighbourhood. The "Plaça d'Espanya", along with the Espanya metro
and railway station, lies on the eastern edge of the neighbourhood. Barcelona's main Sants railway station is just outside the neighbourhood, to the north.
</item 6>

<item 7>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 7>

<item 8>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 8>

<item 9>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 9>

<item 10>
La Liga
A total of 62 teams have competed in La Liga since its inception. Nine teams have been crowned champions, with Real Madrid winning the title a record 33 times
and Barcelona 24 times. After Athletic Bilbao claimed several titles in the league's early years, Real Madrid dominated the championship from the 1950s through
to the 1980s, when Athletic and neighbours Real Sociedad each won the league twice. From the 1990s onwards, Barcelona (14 titles) and Real Madrid (9 titles)
were both prominent, though La Liga also saw other champions, including Atlético Madrid, Valencia, and Deportivo de La Coruña. In the 2010s, Atlético Madrid
became increasingly strong, forming a trio alongside Real Madrid and Barcelona which occupied the podium places exclusively.
</item 10>

<item 11>
El Clásico
El Clásico Team kits Locale Spain Teams Barcelona Real Madrid Latest meeting Real Madrid 2 -- 0 Barcelona Supercopa de España (16 August 2017) Next meeting Real
Madrid v Barcelona La Liga (23 December 2017) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics Meetings total Competitive matches: 235
Exhibition matches: 34 Total matches: 269 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona (20) Total matches: Barcelona (111) Most
player appearances Manolo Sanchís (43) Top scorer Lionel Messi (25) Largest victory Real Madrid 11 -- 1 Barcelona Copa del Rey (19 June 1943)
</item 11>

<item 12>
FC Barcelona
There is often a fierce rivalry between the two strongest teams in a national league, and this is particularly the case in La Liga, where the game between
Barcelona and Real Madrid is known as El Clásico. From the start of national competitions the clubs were seen as representatives of two rival regions in Spain:
Catalonia and Castile, as well as of the two cities. The rivalry reflects what many regard as the political and cultural tensions felt between Catalans and the
Castilians, seen by one author as a re-enactment of the Spanish Civil War.
</item 12>

<item 13>
French and Indian War
The outcome was one of the most significant developments in a century of Anglo - French conflict. France ceded to Great Britain its territory east of the
Mississippi. It ceded French Louisiana west of the Mississippi River (including New Orleans) to its ally Spain in compensation for Spain's loss to Britain of
Florida. (Spain had ceded Florida to Britain in exchange for the return of Havana, Cuba.) France's colonial presence north of the Caribbean was reduced to the
islands of Saint Pierre and Miquelon, confirming Great Britain's position as the dominant colonial power in eastern North America.
</item 13>

<item 14>
2016 UEFA Champions League Final
The 2016 UEFA Champions League Final was the final match of the 2015 -- 16 UEFA Champions League, the 61st season of Europe's premier club football tournament
organised by UEFA, and the 24th season since it was renamed from the European Champion Clubs' Cup to the UEFA Champions League. It was played at the San Siro
stadium in Milan, Italy, on 28 May 2016, between Spanish teams Real Madrid and Atlético Madrid, in a repeat of the 2014 final. It was the second time in the
tournament's history that both finalists were from the same city. Real Madrid won 5 -- 3 on a penalty shoot - out after a 1 -- 1 draw at the end of extra time,
securing a record - extending 11th title in the competition.
</item 14>

<item 15>
El Clásico
El Clásico Team kits -- Real Madrid in white, Barcelona in blue and red Locale Spain Teams Barcelona Real Madrid Latest meeting Barcelona 5 -- 1 Real Madrid La
Liga (28 October 2018) Next meeting Real Madrid v. Barcelona La Liga (3 March 2019) Stadiums Camp Nou (Barcelona) Santiago Bernabéu (Real Madrid) Statistics
Meetings total Competitive matches: 238 Exhibition matches: 34 Total matches: 272 Most wins Competitive matches: Real Madrid (95) Exhibition matches: Barcelona
(20) Total matches: Barcelona (113) Most player appearances Manolo Sanchís (43) Top scorer Lionel Messi (26) Largest victory Real Madrid 11 -- 1 Barcelona Copa
del Rey (19 June 1943)
</item 15>

<item 16>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 16>

<item 17>
El Clásico
The rivalry reflected in El Clásico matches comes about as Real Madrid and Barcelona are the most successful football clubs in Spain. As seen below, Barcelona
leads Real Madrid 94 -- 91 in terms of official overall trophies. While the Inter-Cities Fairs Cup is recognised as the predecessor to the UEFA Cup, it was not
organised by UEFA. Consequently, UEFA does not consider clubs' records in the Fairs Cup to be part of their European record. However, FIFA does view the
competition as a major honour.
</item 17>

<item 18>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 18>

<item 19>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 19>

<item 20>
Napoleon
Unhappy with this change of policy by the Portuguese government, Napoleon sent an army to invade Portugal. On 17 October 1807, 24,000 French troops under
General Junot crossed the Pyrenees with Spanish cooperation and headed towards Portugal to enforce Napoleon's orders. This attack was the first step in what
would eventually become the Peninsular War, a six-year struggle that significantly sapped French strength. Throughout the winter of 1808, French agents became
increasingly involved in Spanish internal affairs, attempting to incite discord between members of the Spanish royal family. On 16 February 1808, secret French
machinations finally materialized when Napoleon announced that he would intervene to mediate between the rival political factions in the country. Marshal Murat
led 120,000 troops into Spain and the French arrived in Madrid on 24 March, where wild riots against the occupation erupted just a few weeks later. Napoleon
appointed his brother, Joseph Bonaparte, as the new King of Spain in the summer of 1808. The appointment enraged a heavily religious and conservative Spanish
population. Resistance to French aggression soon spread throughout the country.
</item 20>
=== END ITEM id=56fb07081ef450f0 ===
