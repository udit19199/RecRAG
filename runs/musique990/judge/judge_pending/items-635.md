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

=== ITEM id=16a79d8f72ac03ae ===
Gold sentences and facts:
Sentence 0: The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
  Fact 0.0: The Pacific Ocean, the moisture-laden air above it, and the storms moving from it over the Oregon coast are major factors in the state's precipitation patterns.
  Fact 0.1: As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply and cools.
  Fact 0.2: As humid ocean air rises over the Coast Range, it loses moisture through condensation, which produces heavy rain.
  Fact 0.3: The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in the coastal mountains.
  Fact 0.4: At lower elevations along the coast, orographic precipitation is less intense.
  Fact 0.5: At lower elevations along the coast, orographic precipitation still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
Sentence 1: Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.
  Fact 1.0: Sandy High School, formerly known as Sandy Union High School, is a public high school in Sandy, Oregon, United States.
  Fact 1.1: Sandy High School was established in 1917.
  Fact 1.2: Sandy High School was originally located in a two-story schoolhouse.
  Fact 1.3: In 1923, Sandy High School was given its own standalone brick structure.
  Fact 1.4: The brick structure is now used as Cedar Ridge Middle School.
  Fact 1.5: The brick structure was given to accommodate a growing student body as the Portland metropolitan area and surrounding cities expanded in population.

Retrieved items:
<item 1>
Sunset Beach, Oregon
Sunset Beach is a small unincorporated community located between the cities of Seaside and Warrenton in Clatsop County, Oregon, United States. Sunset Beach is
located between U.S. Route 101, Neacoxie Lake and the Pacific Ocean. It serves as the northernmost access to the resort community of Surf Pines, and provides
motor vehicle beach access. The "Fort to Sea Trail", which follows the route used by the Lewis and Clark Expedition when hiking from Fort Clatsop to the Pacific
Ocean, ends at the beach access. A beach of the same name is west of the community.
</item 1>

<item 2>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 2>

<item 3>
Emmaus High School
Emmaus High School is a public high school located in Emmaus, Pennsylvania, in the United States. The school serves grades nine through 12 in Pennsylvania's
East Penn School District in the Lehigh Valley region of the state. Emmaus High School is located immediately off Cedar Crest Boulevard, at 500 Macungie Avenue
in Emmaus, a borough southwest of Allentown, Pennsylvania.
</item 3>

<item 4>
Sejong High School (Sejong)
Sejong High School is a public high school located in Jochiwon-eup, Sejong City, South Korea. Its former name was Jochiwon High School.
</item 4>

<item 5>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 5>

<item 6>
Pelham High School (Georgia)
Pelham High School is a public high school located in Pelham, Georgia, United States. The school serves grades 9-12 in the Pelham City School District.
</item 6>

<item 7>
Event Center Arena
Annually, the Event Center hosts the FIRST Robotics Competition Silicon Valley Regional. The San Jose State University Career Center also uses the arena to host
its fall and spring career fairs, which generally feature hundreds of potential employers for students of San José State University.
</item 7>

<item 8>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 8>

<item 9>
Houghton High School
Houghton High School is a high school located in Houghton, Michigan, in the Upper Peninsula. It shares the same building as Houghton Middle School.
</item 9>

<item 10>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 10>

<item 11>
Redan High School
Redan High School is a public secondary school of the DeKalb County School District located in unincorporated DeKalb County, Georgia, United States. The school
is south of the city of Stone Mountain.
</item 11>

<item 12>
Maria Carrillo High School
Maria Carrillo High School is a public high school located in Santa Rosa, California, United States. It is managed by the Santa Rosa City Schools district. It
opened in 1996 and is located in the Rincon Valley neighborhood of Santa Rosa.
</item 12>

<item 13>
Mamaroneck River
The Mamaroneck River is a freshwater stream located in Southern Westchester County, New York. The river forms in White Plains and Harrison and flows south
through Mamaroneck Town and Village, where it empties into Mamaroneck Harbor and Long Island Sound. The name of the river comes from a local native American
word meaning, "where the fresh water meets the salt water." The river flows into Long Island Sound.
</item 13>

<item 14>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 14>

<item 15>
Sam Houston National Forest
The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other
three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina,
Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district
offices located in New Waverly.
</item 15>

<item 16>
Middletown High School (California)
Middletown High School (MHS) is a small public high school located in Middletown, California, United States. It is the only comprehensive high school in the
Middletown Unified School District.
</item 16>

<item 17>
Narraguagus Jr/Sr High School
Narraguagus Jr/Sr High School is a regional secondary school in Harrington, Maine providing education to the communities of Addison, Cherryfield, Columbia,
Columbia Falls, Harrington, and Milbridge. The school is operated by Maine School Administrative District 37 and is named for the Narraguagus River, which flows
through the towns of Cherryfield and Milbridge.
</item 17>

<item 18>
Tamborine Mountain State High School
Tamborine Mountain State High School (TMSHS) is a co-educational, state secondary school located on Tamborine Mountain, Queensland, Australia. Education
Queensland has implemented an enrollment catchment area for Tamborine Mountain State High School.
</item 18>

<item 19>
Tucson, Arizona
Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898
and March 1922.
</item 19>

<item 20>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 20>

<item 21>
Stonesoup School
StoneSoup School was an alternative private school located in Crescent City, Florida in the United States. It was a member of the National Coalition of
Alternative Community Schools.
</item 21>

<item 22>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 22>

<item 23>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 23>

<item 24>
Ramapo, New York
Ramapo is a town in Rockland County, New York, United States. It was originally formed as New Hampstead, in 1791, and became Ramapo in 1828. It shares its name
with the Ramapo River. As of the 2010 census, Ramapo had a total population of 126,595. If Ramapo were incorporated as a city, it would be the sixth-largest
city in the state of New York.
</item 24>

<item 25>
Sa-Hali Secondary School
Sa-Hali Secondary School is a public high school in Kamloops, British Columbia, Canada. It is a part of School District 73 Kamloops/Thompson. Sa-Hali serves
grades 8-12 and it operates on a two semester system.
</item 25>

<item 26>
Legend High School
Legend High School is a public high school in Douglas County School District RE-1. It is the first high school to be located within the city limits of Parker,
Colorado, United States since Parker High School was closed in 1958.
</item 26>

<item 27>
Gaylord High School
Gaylord High School is located in Gaylord, Michigan, United States. It is the fifth-largest high school in the Big North Athletic Conference, serving
approximately 1019 students in grades 9-12. This classifies it as a "Class A" high school. GHS is part of Gaylord Community Schools. Its location places it in
the MHSAA's Big North Conference and the MSBOA's District II. GHS employs 53 teachers. , the Principal is Chris Hodges.
</item 27>

<item 28>
Maynard Evans High School
Maynard Evans High School is a high school located in Orlando, Florida, United States, served by Orange County Public Schools. The school's name is often
shortened to "Evans High School" or "E-HIGH", and the mascot for the school are the Trojans.
</item 28>

<item 29>
Pangasinan School of Arts and Trades
Pangasinan School of Arts and Trades, also referred to as PSAT, is a government institution of technical vocation education and training higher learning located
in Alvear Street, Lingayen, Pangasinan, Philippines. PSAT is duly registered by the Technical Education and Skills Development Authority. All PSAT programs are
accredited by the Technical Education and Skills Development Authority (TESDA).
</item 29>

<item 30>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 30>

<item 31>
Del Campo High School
Del Campo High School Location Fair Oaks, California Information Type Public high school Established 1963 School district San Juan Unified School District
Principal Josh Gumacal Grades 9 to 12 Enrollment 1,803 (2014 - 15) Campus Suburban Color (s) Blue & Gold Team name Cougars Rivals Casa Roble High School, Bella
Vista High School Newspaper Roar Website Del Campo High School Online
</item 31>

<item 32>
Service High School
Robert Service High School is a public high school in Anchorage, Alaska. It had an enrollment of 1,779 students as of August 2, 2016. Serving grades 9 through
12, the school was named for the poet Robert W. Service. Part of the Anchorage School District, the school opened in 1971 and was the last of four high schools
built by the district (its lineal predecessor, the Anchorage Independent School District) within a decade. Service High originally operated as Service-Hanshew;
as was the case common within Anchorage during that time, junior and senior high schools shared a single building. Included in the case with other junior-senior
high schools in Anchorage, a separate structure was built to educate the junior student body and referred as Hanshew Middle School in the period of the 1980s
oil glut. This is located approximately two miles west of Service along the Lake Otis Parkway. The school completed a partial renovation in 2005. The official
school colors are green and gold, and its mascot is the cougar. Service High School's current principal is Frank Hauser.
</item 32>

<item 33>
Margate City Schools
The Margate City Schools are a community public school district that serves students in kindergarten through eighth grade from Margate City, in Atlantic County,
New Jersey, United States. Students from Longport Borough, a non-operating school district, jointly attend the district's schools.
</item 33>

<item 34>
River Valley High School (Michigan)
River Valley High School is the high school for the River Valley School District located in Three Oaks, Michigan, United States. River Valley High School houses
grades 6-12.
</item 34>

<item 35>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 35>

<item 36>
Rio Linda High School
Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified
School District, and was formerly part of the Grant Unified School District.
</item 36>

<item 37>
Hephzibah High School
Hephzibah High School is a high school located in south Richmond County in the town of Hephzibah, Georgia, United States. It is the largest high school, by
attendance, in the Richmond County School System. It is located in a rural area and its students generally live in a rural or suburban setting.
</item 37>

<item 38>
Anahuac National Wildlife Refuge
The Anahuac National Wildlife Refuge (NWR) is a wildlife conservation area along the coast of Texas (USA), west of the town of High Island, Texas. It borders
East Bay, part of the Galveston Bay complex, behind Bolivar Peninsula at the Gulf of Mexico.
</item 38>

<item 39>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 39>

<item 40>
Beaver Dam High School (Wisconsin)
Beaver Dam High School is a public high school located in Beaver Dam, Wisconsin. It is a part of the Beaver Dam Unified School District. it had an enrollment of
1,045 students. Its mascot is the Golden Beaver.
</item 40>

<item 41>
Early College High School (Salem, Oregon)
Early College High School is a high school in Salem, Oregon, United States that allows high school students to pursue college education early, similar to dual
enrollment programs. When the students begin their junior year they enter cohort 2, which means that they are starting half college classes and half high school
classes. By the time the student is in their senior year they are expected to be in cohort 3 (taking all college classes). Early College High School is located
on the campus of Chemeketa Community College.
</item 41>

<item 42>
Buena Vista High School (Texas)
Buena Vista High School or Buena Vista School is a public high school located in Imperial, Texas (USA) and classified as a 1A school by the UIL. It is part of
the Buena Vista Independent School District located in extreme north central Pecos County. In 2015, the school was rated "Met Standard" by the Texas Education
Agency.
</item 42>

<item 43>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 43>

<item 44>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 44>

<item 45>
Sandy McCarthy
Sandy McCarthy (born June 15, 1972) is a Canadian retired professional ice hockey right winger who played 11 seasons in the National Hockey League (NHL) with
the Calgary Flames, Tampa Bay Lightning, Philadelphia Flyers, Carolina Hurricanes, New York Rangers and Boston Bruins.
</item 45>

<item 46>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 46>

<item 47>
Ozona High School
Ozona High School is a public high school located in Ozona, Texas (USA) and classified as a 2A school by the UIL. It is part of the Crockett County Consolidated
Common School District which covers all of Crockett County. Although the district is county-wide, the high school goes by Ozona. Ozona High School is known for
the Lion Band. Although there is a lack of an FFA, CDE and LDE program, there is a stock show and 4-H program that is strong in the community. In 2015, the
school was rated "Met Standard" by the Texas Education Agency.
</item 47>

<item 48>
Grease (film)
In the summer of 1958, greaser Danny Zuko and sweet Australian girl Sandy Olsson meet at the beach and fall in love. When the summer comes to an end, Sandy,
whose family is returning to Australia, worries that they might never meet again, but Danny tells her that their love is ``only the beginning. ''At the
beginning of the new school year at Rydell High School (`` Grease''), Danny reunites with his fellow gang members, the T - Birds, of whom his best friend
Kenickie, along with Doody, Sonny, and Putzie are members. Meanwhile, unbeknownst to Danny, Sandy arrives at school, with her family's plans having changed,
with her new friend Frenchy, a member of the Pink Ladies. Other Pink Ladies Rizzo, Marty, and Jan also arrive, excited to be seniors, as does Patty Simcox, a
high - achieving cheerleader.
</item 48>

<item 49>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 49>

<item 50>
The Green (Dartmouth College)
The Green (formally the College Green) is a grass-covered field and common space at the center of Dartmouth College, an Ivy League university located in
Hanover, New Hampshire, United States. It was among the first parcels of land obtained by the College upon its founding in 1769, and is the only creation of the
18th century remaining at the center of the campus. After being cleared of pine trees, it initially served as a pasture and later as an athletic field for
College sporting events. Today, it is a central location for rallies, celebrations, and demonstrations, and serves as a general, all-purpose recreation area.
The College describes the Green as "historic" and as the "emotional center" of the institution.
</item 50>

<item 51>
Sandy High School
Sandy High School (formerly known as Sandy Union High School) is a public high school in Sandy, Oregon, United States, established in 1917. Originally located
in a two-story schoolhouse, the high school was given its own standalone brick structure, used now as Cedar Ridge Middle School, in 1923, to accommodate a
growing student body as the Portland metropolitan area and surrounding cities expanded in population.
</item 51>

<item 52>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 52>

<item 53>
Climate of Oregon
The Pacific Ocean, the moisture - laden air above it, and the storms moving from it over the Oregon coast, are major factors in the state's precipitation
patterns. As humid ocean air flows east from the ocean and encounters the Coast Range, it rises steeply, cools, and loses moisture through condensation, which
produces heavy rain. The heaviest precipitation in the state occurs at 2,000 to 4,000 feet (610 to 1,220 m) above sea level in these coastal mountains. At lower
elevations along the coast, orographic precipitation is less intense but still produces 60 to 80 inches (1,500 to 2,000 mm) a year.
</item 53>

<item 54>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 54>

<item 55>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 55>

<item 56>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 56>

<item 57>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 57>

<item 58>
Abbott High School
Abbott High School is a public high school located in Abbott, Texas (USA) and classified as a 1A school by the UIL. It is part of the Abbott Independent School
District located in southern Hill County. In 2015, the school was rated "Met Standard" by the Texas Education Agency.
</item 58>

<item 59>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 59>

<item 60>
Fenton High School (Illinois)
Fenton High School, or FHS, is a public four-year high school located in Bensenville, Illinois, located on the western border of Chicago, Illinois, in the
United States. It is the only school in Community High School District 100.
</item 60>

<item 61>
Ashland Community High School
Ashland Community High School was located in Ashland, Maine, USA. It was part of Maine School Administrative District 32, or MSAD 32, which serves Ashland,
Garfield Plantation, Masardis, Oxbow, Portage Lake and Sheridan, Maine. There was a student population of 200 in school grades 7–12, with eighteen faculty
members as well as administrators, a counselor and three support personnel. The school had achieved accredited status with the New England Association of
Schools and Colleges.
</item 61>

<item 62>
Farragut High School
Farragut High School, located at 11237 Kingston Pike, serves as a high school in Farragut, a suburb of Knoxville, Tennessee. Knox County Schools, the unified
Knox County, Tennessee school district, operates the school.
</item 62>

<item 63>
Westerly High School
Westerly High School is a public high school located in Westerly, Rhode Island, United States. The school is part of Westerly Public Schools.
</item 63>

<item 64>
List of Canada hurricanes
October 29 -- 30, 2012: Hurricane Sandy crossed into Canada on October 29 through to early October 30, bringing heavy rain, high winds, and in some places,
snow, to Ontario, Quebec and the Maritimes.
</item 64>

<item 65>
Crawford High School (Texas)
Crawford High School is a 2A high school located in Crawford, Texas (USA). It is part of the Crawford Independent School District located in northwestern
McLennan County. In 2011, the school was rated "Recognized" by the Texas Education Agency.
</item 65>

<item 66>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 66>

<item 67>
East Ridge High School (Minnesota)
East Ridge High School is one of two public high schools located in Woodbury, Minnesota, United States, the other being Woodbury High School. It is operated by
South Washington County Schools.
</item 67>

<item 68>
Maquoketa Community High School
Maquoketa Community High School is a public high school in Maquoketa, Iowa, United States. It is located at 600 Washington, Maquoketa, Iowa.
</item 68>

<item 69>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 69>

<item 70>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 70>

<item 71>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 71>

<item 72>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 72>

<item 73>
Kimbrough Memorial Stadium
Kimbrough Memorial Stadium is a stadium in Canyon, Texas. It is owned by Canyon Independent School District, and is primarily primarily used for American
football. It is the home stadium for Canyon High School and Randall High School of Canyon Independent School District, and is the former home of West Texas A&M
University. The stadium holds 20,000 people and was built in 1959. It was originally called Buffalo Bowl on Canyon Hill but was renamed Kimbrough Memorial
Stadium in 1971 in honor of the late West Texas State University football coach and athletic director Frank Kimbrough.
</item 73>

<item 74>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 74>

<item 75>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 75>

<item 76>
Friends School Mullica Hill
Friends School Mullica Hill is accredited by the Middle States Association of Colleges and Schools, Commission on Elementary Schools, and is a member of the
National Association of Independent Schools, the Association of Delaware Valley Independent Schools and the New Jersey Association of Independent Schools.
</item 76>

<item 77>
Neptune
Neptune's weather is characterised by extremely dynamic storm systems, with winds reaching speeds of almost 600 m/s (2,200 km/h; 1,300 mph)—nearly reaching
supersonic flow. More typically, by tracking the motion of persistent clouds, wind speeds have been shown to vary from 20 m/s in the easterly direction to 325
m/s westward. At the cloud tops, the prevailing winds range in speed from 400 m/s along the equator to 250 m/s at the poles. Most of the winds on Neptune move
in a direction opposite the planet's rotation. The general pattern of winds showed prograde rotation at high latitudes vs. retrograde rotation at lower
latitudes. The difference in flow direction is thought to be a "skin effect" and not due to any deeper atmospheric processes. At 70° S latitude, a high-speed
jet travels at a speed of 300 m/s.
</item 77>

<item 78>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 78>

<item 79>
Fullerton Union High School
Fullerton Union High School is a public high school located in the Orange County, California city of Fullerton, United States operated by the Fullerton Joint
Union High School District.
</item 79>

<item 80>
Monmouth-Roseville High School
Monmouth-Roseville High School, or MRHS, is a public four-year high school located at 325 West 1st Avenue in Monmouth, Illinois, a city of Warren County,
Illinois, in the Midwestern United States. MRHS is part of Monmouth-Roseville Community Unit School District 238, which also includes Monmouth-Roseville Junior
High School, Central Intermediate School, Harding Primary School, and Lincoln Early Childhood School. The campus is located in Monmouth, IL, 17 miles west of
Galesburg, Illinois, and serves a mixed city, village, and rural residential community. The school is in the Galesburg micropolitan statistical area which
includes all of Knox and Warren counties. The school is located less than 1 mile from Monmouth College.
</item 80>

<item 81>
Cuyamaca Outdoor School
Opened in 1946, Cuyamaca Outdoor School, the first Outdoor School in California and the only Outdoor School in San Diego County that is certified by ROSS
(Residential Outdoor Science Schools) and COSA (California Outdoor Schools Administration), is owned by San Diego County Office of Education and located in the
Cuyamaca Rancho State Park and Cleveland National Forest in Descanso, California. During the school year students, generally 6th graders, come to learn subjects
related to outdoor education, staying between four and five days. On campus there are several dormitory facilities, a dining hall, multipurpose room, activity
building and infirmary. The construction of several new buildings on campus has been "certified gold" by the U.S. Green Building Council.
</item 81>

<item 82>
Wellington High School (Texas)
Wellington High School is a public high school located in the city of Wellington, Texas, in Collingsworth County, United States and classified as a 2A school by
the UIL. It is a part of the Wellington Independent School District located in south central Collingsworth County. In 2015, the school was rated "Met Standard"
by the Texas Education Agency.
</item 82>

<item 83>
Herbert Henry Dow High School
Herbert Henry Dow High School is a public high school located in Midland, Michigan. The school, a part of Midland Public Schools, is a National Blue Ribbon
School of Excellence and in 2008 was named one of the top 20 High Schools in Michigan in a study commissioned by US News & World Report.
</item 83>

<item 84>
The Second Hurricane
The Second Hurricane is an opera in two acts by Aaron Copland to a libretto by Edwin Denby. Specifically written for school performances, it lasts just under an
hour and premiered on April 21, 1937, at the Henry Street Settlement playhouse in New York City. Set in the United States in the 1930s, the opera tells the
story of a group of high school students who become trapped on an island while working to rescue the victims of a hurricane.
</item 84>

<item 85>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 85>

<item 86>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 86>

<item 87>
Gravel Hill, Delaware
Gravel Hill is an unincorporated community in Sussex County, Delaware, United States. Gravel Hill is located at the intersection of U.S. Route 9/Delaware Route
404 and Delaware Route 30 east of Georgetown.
</item 87>

<item 88>
Little Village Lawndale High School Campus
Little Village Lawndale High School Campus is a public high school located in the South Lawndale neighborhood of Chicago, Illinois. The campus contains four
autonomous small schools with some shared facilities. LVLHS has a unique campus design that reflects its original inception from a hunger strike in 2001. In
2001, 14 parents and grandparents staged a 19-day hunger strike to urge politicians to fulfill promises to build a high school in the child and adolescent dense
Little Village neighborhood.
</item 88>

<item 89>
Eureka Springs High School
Eureka Springs High School is a public secondary school for students in grades nine through twelve located in Eureka Springs, Arkansas, United States. It is one
of three public high schools located in Carroll County and the sole high school administered by the Eureka Springs School District.
</item 89>

<item 90>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 90>

<item 91>
Deception Bay State High School
Deception Bay State High School is a co-educational, state run high school located in Deception Bay, Queensland, Australia. The School services the Deception
Bay area's high school students- years 7 to 12.
</item 91>

<item 92>
Pulaski High School
Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and
Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
</item 92>

<item 93>
Climate of California
During the cooler winter months (October -- March), the Coachella Valley regularly has the warmest winter temperatures out of any place west of the Rocky
Mountains. East Los Angeles, the Gateway Cities, and parts of the San Gabriel Valley average the warmest winter high temps (72 ° F, 22 ° C) in all of the
western U.S., and Santa Monica averages the warmest winter lows (52 ° F, 11 ° C) in all of the western U.S. Palm Springs, a city in the Coachella Valley,
averages high / low / mean temperatures of 75 ° F / 50 ° F / 63 ° F, (24 ° C / 10 ° C / 17 ° C) respectively during the period of cooler weather from November
to April.
</item 93>

<item 94>
Waukee High School
Waukee High School (also known as Waukee Senior High School) is a three-year public high school in Waukee, Iowa, United States. The school hosts grades 10-12.
It is run by the Waukee Community School District. Freshmen attend one of two separate 8/9 schools, Prairieview or Timberline.
</item 94>

<item 95>
Eagle Field (stadium)
Eagle Field is a soccer-specific stadium located in Rock Hill, South Carolina, United States, on the campus of Winthrop University.
</item 95>

<item 96>
Hillcrest High School (Springfield, Missouri)
Hillcrest High School is a high school located at 3319 N. Grant Avenue in Springfield, Missouri. Hillcrest High School is one of five public high schools in
Springfield Public Schools. It is located in the north part of Springfield. It was opened in 1958. As of 2015, there was an enrollment of 1,054 students, making
it the smallest of the five public high schools in Springfield.
</item 96>

<item 97>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 97>

<item 98>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 98>

<item 99>
Shannon Brook
The Shannon Brook, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 99>

<item 100>
Indian River Charter High School
Founded in 1998, Indian River Charter High School enrolls 750 students in grades 9 through 12. Located next door to Indian River State College’s Mueller Campus,
students are encouraged to participate in dual enrollment. IRCHS has regularly rated an “A” or “B” school by Florida’s School Rating System and has been the
highest rated high school in Indian River County for the past ten years. Students shoulder a great deal of responsibility within the school environment, from
the open campus, to Homebase expectations, and participation in community projects such as cultural events, government meetings, and volunteer activities. Each
student is expected to follow a seven point behavior contract in order to remain a student at IRCHS. All students, staff and board members are required to
submit to random drug testing in order to remain in the school.
</item 100>
=== END ITEM id=16a79d8f72ac03ae ===

=== ITEM id=672732ad9a049669 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded March 19, 1958.
  Fact 0.2: The article gives the age of Warner Bros. Records as 60 years ago (1958-03-19).
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: WEA International distributes Warner Bros. Records outside the US.
  Fact 0.6: Rhino Entertainment Company handles re-issues for Warner Bros. Records.
  Fact 0.7: Warner Bros. Records has various genres.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: The official website of Warner Bros. Records is warnerbrosrecords.com.
Sentence 1: ``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar on the recording. In the film, the full song is heard in the film's ending scene.
  Fact 1.0: Top Gun Anthem is an instrumental rock composition.
  Fact 1.1: Top Gun Anthem is the theme for the 1986 film Top Gun.
  Fact 1.2: Harold Faltermeyer wrote the music for Top Gun Anthem.
  Fact 1.3: Steve Stevens played guitar on the Top Gun Anthem recording.
  Fact 1.4: In the film Top Gun, the full song is heard in the film's ending scene.
Sentence 2: Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
  Fact 2.0: Atomic Playboys is the first studio album by guitarist Steve Stevens.
  Fact 2.1: Atomic Playboys was released in 1989 through Warner Bros. Records.
  Fact 2.2: A remastered edition of Atomic Playboys containing two bonus tracks was reissued on August 5, 2013 through Rock Candy Records.
  Fact 2.3: The Atomic Playboys album reached No. 119 on the U.S. Billboard 200 chart.
  Fact 2.4: The cover art of Atomic Playboys was done by surrealist artist H.R. Giger.
  Fact 2.5: H.R. Giger designed the Xenomorph creature in the Alien film series.

Retrieved items:
<item 1>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 1>

<item 2>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 2>

<item 3>
Back to the Future (soundtrack)
Back to the Future: Music from the Motion Picture Soundtrack is the soundtrack album to the film of the same name. It was released on July 8, 1985 by MCA
Records. The album included two tracks culled from Alan Silvestri's compositions for the film, two tracks from Huey Lewis and the News, two songs played by the
fictional band Marvin Berry and The Starlighters, one played by Marty McFly and The Starlighters, and two pop songs that are only very briefly heard in the
background of the film.
</item 3>

<item 4>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 4>

<item 5>
Top Gun Anthem
``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar
on the recording. In the film, the full song is heard in the film's ending scene.
</item 5>

<item 6>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 6>

<item 7>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 7>

<item 8>
Licence to Kill (soundtrack)
``Licence to Kill ''-- Gladys Knight`` Wedding Party'' -- Ivory ``Dirty Love ''-- Tim Feehan`` Pam'' ``If You Asked Me To ''-- Patti LaBelle`` James & Felix on
Their Way to Church'' ``His Funny Valentine ''`` Sanchez Is in the Bahamas / Shark Fishing'' ``Ninja ''`` Licence Revoked''
</item 8>

<item 9>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 9>

<item 10>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 10>

<item 11>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 11>

<item 12>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 12>

<item 13>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 13>

<item 14>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 14>

<item 15>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 15>

<item 16>
Atomic Playboys
Atomic Playboys is the first studio album by guitarist Steve Stevens, released in 1989 through Warner Bros. Records; a remastered edition containing two bonus
tracks was reissued on August 5, 2013 through Rock Candy Records. The album reached No. 119 on the U.S. "Billboard" 200 chart. The cover art was done by
surrealist artist H.R. Giger, who designed the Xenomorph creature in the "Alien" film series.
</item 16>

<item 17>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 17>

<item 18>
Thrill of a Lifetime (album)
Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol
Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
</item 18>

<item 19>
Smokey and the Bandit
The theme music, ``East Bound and Down '', was sung and co-written by Reed (credited under his birth name, Jerry Hubbard) and Dick Feller. It became Reed's
signature song and is found on multiple albums, including Country Legends and his live album Jerry Reed: Live Still. In 1991 it was arranged for orchestra by
Crafton Beck and recorded by Erich Kunzel and the Cincinnati Pops Orchestra for their album Down on the Farm. Several other groups, such as US rock band Tonic,
have also covered it. Reed also penned and performed the song for the opening credits, entitled`` The Legend'', which tells of some of The Bandit's escapades
prior to the events of the film, and the ballad ``The Bandit '', which features in several versions in the movie and on the soundtrack. Reed's hit
notwithstanding, Bill Justis is the first name on the credits for the soundtrack as he composed and arranged original music throughout the film. Musicians such
as Beegie Adair and George Tidwell played on the soundtrack as part of long careers in music.
</item 19>

<item 20>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 20>
=== END ITEM id=672732ad9a049669 ===

=== ITEM id=763251961332e893 ===
Gold sentences and facts:
Sentence 0: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 0.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 0.1: Sega Enterprises followed suit by launching the Mega Drive in 1988.
  Fact 0.2: The PC Engine was launched in North America in 1989 as the TurboGrafx-16.
  Fact 0.3: The Mega Drive was launched in North America in 1989 as the Genesis.
  Fact 0.4: Both the PC Engine and the Mega Drive were built on 16-bit architectures.
  Fact 0.5: Both the PC Engine and the Mega Drive offered improved graphics and sound over the 8-bit NES.
  Fact 0.6: It took several years for Sega's system to become successful.
  Fact 0.7: Nintendo executives were in no rush to design a new system.
  Fact 0.8: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 1: Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The show also often used sound effects for the actions of not only Bigfoot, but others as well.
  Fact 1.0: Bigfoot is a racing video game.
  Fact 1.1: Bigfoot was released in July 1990 for the Nintendo Entertainment System.
  Fact 1.2: Bigfoot was developed by Beam Software.
  Fact 1.3: Bigfoot was published by Acclaim.
  Fact 1.4: The game was advertised by the legendary monster truck of the same name.
  Fact 1.5: The advertisement appeared in the cartoon segment of the 1990 television show 'Video Power'.
  Fact 1.6: The cartoon segment was titled 'The Power Team'.
  Fact 1.7: The show also often used sound effects for the actions of Bigfoot.
  Fact 1.8: The show also often used sound effects for the actions of others.
Sentence 2: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 2.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 2.1: The NES was developed and manufactured by Nintendo.
  Fact 2.2: The NES was initially released in Japan as the Family Computer (also known as Famicom, abbreviated as FC).
  Fact 2.3: The Family Computer was released in Japan on July 15, 1983.
  Fact 2.4: The NES was later released in North America during 1985.
  Fact 2.5: The NES was later released in Europe during 1986.
  Fact 2.6: The NES was later released in Australia in 1987.
  Fact 2.7: In South Korea, the NES was known as the Hyundai Comboy.
  Fact 2.8: In South Korea, the Hyundai Comboy was distributed by SK Hynix.
  Fact 2.9: SK Hynix was then known as Hyundai Electronics.
  Fact 2.10: The NES was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Sonic the Hedgehog (1991 video game)
Sonic the Hedgehog is a platform video game developed by Sonic Team and published by Sega for the Sega Genesis console. The game was first released in North
America in June 1991, and in PAL regions and Japan the following month. The game features an anthropomorphic hedgehog named Sonic in a quest to defeat Doctor
Robotnik, a scientist who has imprisoned animals in robots and stolen the magical Chaos Emeralds. Sonic the Hedgehog's gameplay involves collecting rings as a
form of health and a simple control scheme, with jumping and attacking controlled by a single button.
</item 1>

<item 2>
Super Genjin 2
, is a 1995 2D platform video game by Hudson Soft for Super Famicom. It is the sequel to "Super Bonk" in the "Bonk" series, and the only platform game in the
series never to be released outside Japan.
</item 2>

<item 3>
Little Samson
Little Samson, known in Japan as , is a 1992 action platformer video game developed by Takeru and published by Taito Corporation for the Nintendo Entertainment
System.
</item 3>

<item 4>
Super Nintendo Entertainment System
The Super Nintendo Entertainment System (officially abbreviated the Super NES[b] or SNES[c], and commonly shortened to Super Nintendo[d]) is a 16-bit home video
game console developed by Nintendo that was released in 1990 in Japan and South Korea, 1991 in North America, 1992 in Europe and Australasia (Oceania), and 1993
in South America. In Japan, the system is called the Super Famicom (Japanese: スーパーファミコン, Hepburn: Sūpā Famikon?, officially adopting the abbreviated name of its
predecessor, the Family Computer), or SFC for short. In South Korea, it is known as the Super Comboy (슈퍼 컴보이 Syupeo Keomboi) and was distributed by Hyundai
Electronics. Although each version is essentially the same, several forms of regional lockout prevent the different versions from being compatible with one
another. It was released in Brazil on September 2, 1992, by Playtronic.
</item 4>

<item 5>
Bigfoot (video game)
Bigfoot is a racing video game released in July 1990 for the Nintendo Entertainment System. It was developed by Beam Software and published by Acclaim. The game
was advertised by the legendary monster truck of the same name in the cartoon segment of the 1990 television show, "Video Power", titled "The Power Team". The
show also often used sound effects for the actions of not only Bigfoot, but others as well.
</item 5>

<item 6>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 6>

<item 7>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 7>

<item 8>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 8>

<item 9>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 9>

<item 10>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 10>
=== END ITEM id=763251961332e893 ===
