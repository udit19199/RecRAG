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

=== ITEM id=facc99852cf1d75f ===
Gold sentences and facts:
Sentence 0: Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a "nursling" or "one who is nourished".
  Fact 0.0: Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele.
  Fact 0.1: Alma mater was later an honorific title in Catholicism for the Virgin Mary.
  Fact 0.2: Alma mater entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ('nurturing mother of studies').
  Fact 0.3: The University of Bologna's motto describes its heritage as the oldest operating university in the Western world.
  Fact 0.4: Alma mater is related to alumnus.
  Fact 0.5: Alumnus is a term used for a university graduate.
  Fact 0.6: Alumnus literally means a 'nursling' or 'one who is nourished'.
Sentence 1: Hillcrest High School is a high school located at 3319 N. Grant Avenue in Springfield, Missouri. Hillcrest High School is one of five public high schools in Springfield Public Schools. It is located in the north part of Springfield. It was opened in 1958. As of 2015, there was an enrollment of 1,054 students, making it the smallest of the five public high schools in Springfield.
  Fact 1.0: Hillcrest High School is located at 3319 N. Grant Avenue in Springfield, Missouri.
  Fact 1.1: Hillcrest High School is one of five public high schools in Springfield Public Schools.
  Fact 1.2: Hillcrest High School is located in the north part of Springfield.
  Fact 1.3: Hillcrest High School was opened in 1958.
  Fact 1.4: As of 2015, Hillcrest High School had an enrollment of 1,054 students.
  Fact 1.5: As of 2015, Hillcrest High School was the smallest of the five public high schools in Springfield.
Sentence 2: The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to the university for restoration in 2012 and was returned to its site in the spring of 2014.
  Fact 2.0: The Alma Mater is a bronze statue by sculptor Lorado Taft.
  Fact 2.1: The Alma Mater statue is a beloved symbol of the University of Illinois at Urbana-Champaign.
  Fact 2.2: The statue weighs 10,000 pounds.
  Fact 2.3: The statue depicts a mother-figure wearing academic robes.
  Fact 2.4: The statue is flanked by two attendant figures representing 'Learning' and 'Labor'.
  Fact 2.5: The two attendant figures are named after the University's motto, 'Learning and Labor.'
  Fact 2.6: The statue is sited at the corner of Green and Wright Streets at the heart of the campus.
  Fact 2.7: The statue is an iconic figure for the university.
  Fact 2.8: The statue is a popular backdrop for student graduation photos.
  Fact 2.9: The statue is appreciated for its romantic, heraldic overtones and warmth of pose.
  Fact 2.10: The statue was removed from its site at the entrance to the university for restoration in 2012.
  Fact 2.11: The statue was returned to its site in the spring of 2014.
Sentence 3: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate. Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
  Fact 3.0: Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina.
  Fact 3.1: The land Springfield now occupies was originally settled by trappers and traders who came to the Sangamon River in 1818.
  Fact 3.2: The settlement's first cabin was built in 1820 by John Kelly.
  Fact 3.3: The first cabin was located at what is now the northwest corner of Second Street and Jefferson Street.
  Fact 3.4: In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading opportunities.
  Fact 3.5: Settlers from Kentucky, Virginia, and as far as North Carolina came to the city.
  Fact 3.6: By 1832, Senator Calhoun had fallen out of favor with the public.
  Fact 3.7: By 1832, the town renamed itself Springfield, after Springfield, Massachusetts.
  Fact 3.8: At that time, Springfield, Massachusetts was comparable to modern-day Silicon Valley.
  Fact 3.9: Springfield, Massachusetts was known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory.
  Fact 3.10: Springfield, Massachusetts had built itself up from frontier outpost to national power through ingenuity.
  Fact 3.11: The newly named Springfield, Illinois sought to emulate Springfield, Massachusetts.
  Fact 3.12: Kaskaskia was the first capital of the Illinois Territory from its organization in 1809.
  Fact 3.13: Kaskaskia continued as the capital through statehood in 1818 and through the first year as a state in 1819.
  Fact 3.14: Vandalia was the second state capital of Illinois from 1819 to 1839.
  Fact 3.15: Springfield became the third and current capital of Illinois in 1839.
  Fact 3.16: The designation of Springfield as capital was largely due to the efforts of Abraham Lincoln and his associates.
  Fact 3.17: Abraham Lincoln and his associates were nicknamed the 'Long Nine'.
  Fact 3.18: The Long Nine had a combined height of 54 feet (16 m).

Retrieved items:
<item 1>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 1>

<item 2>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 2>

<item 3>
Santa Monica, California
Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the
area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two
different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast
day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were
reminiscent of the tears that Saint Monica shed over her son's early impiety.
</item 3>

<item 4>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 4>

<item 5>
Tucson, Arizona
On Sentinel Peak (also known as "'A' Mountain"), just west of downtown, there is a giant "A" in honor of the University of Arizona. Starting in about 1916, a
yearly tradition developed for freshmen to whitewash the "A", which was visible for miles. However, at the beginning of the Iraq War, anti-war activists painted
it black. This was followed by a paint scuffle where the "A" was painted various colors until the city council intervened. It is now red, white and blue except
when it is white or another color decided by a biennial election. Because of the three-color paint scheme often used, the shape of the A can be vague and
indistinguishable from the rest of the peak. The top of Sentinel Peak, which is accessible by road, offers an outstanding scenic view of the city looking
eastward. A parking lot located near the summit of Sentinel Peak was formerly a popular place to watch sunsets or view the city lights at night.
</item 5>

<item 6>
History of Mexico City
At its height, just before the Spanish arrived, Tenochtitlan was the center of the vast Aztec Empire, stretching from the Atlantic to Pacific coasts and south
towards the Yucatán Peninsula and Oaxaca. With a vast income of tribute, Tenochtitlan grew to become one of the largest and richest urban areas in the world at
that time. The city had services and infrastructure that was unheard of in the rest of the world: potable water brought in by aqueducts, drainage systems and
wide, paved streets. Their markets boasted of products from nearly every part of Mesoamerica.
</item 6>

<item 7>
Borough House Plantation
Borough House Plantation, also known as Borough House, Hillcrest Plantation and Anderson Place, is an historic plantation on South Carolina Highway 261, north
of its intersection with U.S. Route 76/US Route 378 in Stateburg, in the High Hills of Santee near Sumter, South Carolina. A National Historic Landmark, the
plantation is noted as the largest assemblage of high-style pisé (rammed earth) structures in the United States. The main house and six buildings on the
plantation were built using this technique, beginning in 1821. The plantation is also notable as the home of Confederate Army General Richard H. Anderson.
</item 7>

<item 8>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 8>

<item 9>
Sierra Linda High School
Sierra Linda High School is a high school located in the west part of Phoenix, Arizona, USA, administered by the Tolleson Union High School District. It had
1,787 students as of October 1, 2013. It opened in 2008; due to facility issues, students attended the first semester of classes at La Joya Community High
School, then moved into the campus in January 2009. Students of the 2012 cohort were the first graduating class, with approximately 355 students.
</item 9>

<item 10>
Mission San Juan Capistrano
San Juan Capistrano, California 92675 Coordinates 33 ° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Coordinates: 33
° 30 ′ 10 ''N 117 ° 39 ′ 46'' W ﻿ / ﻿ 33.50278 ° N 117.66278 ° W ﻿ / 33.50278; - 117.66278 Name as founded La Misión de San Juan Capistrano de Sajavit English
translation The Mission of Saint John Capistrano of Sajavit Patron Saint John of Capestrano Nickname (s) ``Jewel of the Missions ''`` Mission of the Swallow''
``Mission of the Tragedies ''Founding date October 30, 1775 (1st) November 1, 1776 (2nd) it was the 4th mission.
</item 10>

<item 11>
Alma mater
Before its current usage, alma mater was an honorific title for various Latin mother goddesses, especially Ceres or Cybele, and later in Catholicism for the
Virgin Mary. It entered academic usage when the University of Bologna adopted the motto Alma Mater Studiorum ("nurturing mother of studies"), which describes
its heritage as the oldest operating university in the Western world. It is related to alumnus, a term used for a university graduate that literally means a
"nursling" or "one who is nourished".
</item 11>

<item 12>
Olympian Village, Missouri
Olympian Village is a city in Jefferson County, Missouri, United States. The population was 774 at the 2010 census. The city was named in honor of Greek myth
and culture. Some street names include Parthenon Drive, Kronos Drive, Hercules Place, Plato Place and Pheidippides Place.
</item 12>

<item 13>
Mexico City
The politics pursued by the administrations of heads of government in Mexico City since the second half of the 20th century have usually been more liberal than
those of the rest of the country, whether with the support of the federal government—as was the case with the approval of several comprehensive environmental
laws in the 1980s—or through laws recently approved by the Legislative Assembly. In April of the same year, the Legislative Assembly expanded provisions on
abortions, becoming the first federal entity to expand abortion in Mexico beyond cases of rape and economic reasons, to permit it regardless of the reason
should the mother request it before the twelfth week of pregnancy. In December 2009, the Federal District became the first city in Latin America, and one of
very few in the world, to legalize same-sex marriage.
</item 13>

<item 14>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 14>

<item 15>
List of capitals in the United States
Washington, D.C. is the current federal capital city of the United States, as it has been since 1800. Each U.S. state has its own capital city, as do many of
its Insular areas. Historically, most states have not changed their capital city since becoming a state, but the capital cities of their respective preceding
colonies, territories, kingdoms, and republics typically changed multiple times. There have also been other governments within the current borders of the United
States with their own capitals, such as the Republic of Texas, Native American nations, and other unrecognized governments.
</item 15>

<item 16>
North Carolina
In Raleigh many tourists visit the Capital, African American Cultural Complex, Contemporary Art Museum of Raleigh, Gregg Museum of Art & Design at NCSU, Haywood
Hall House & Gardens, Marbles Kids Museum, North Carolina Museum of Art, North Carolina Museum of History, North Carolina Museum of Natural Sciences, North
Carolina Sports Hall of Fame, Raleigh City Museum, J. C. Raulston Arboretum, Joel Lane House, Mordecai House, Montfort Hall, and the Pope House Museum. The
Carolina Hurricanes NHL hockey team is also located in the city.
</item 16>

<item 17>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 17>

<item 18>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 18>

<item 19>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 19>

<item 20>
Alma Mater (Illinois sculpture)
The Alma Mater is a bronze statue by sculptor Lorado Taft, a beloved symbol of the University of Illinois at Urbana-Champaign. The 10,000-pound statue depicts a
mother-figure wearing academic robes and flanked by two attendant figures representing "Learning" and "Labor", after the University's motto "Learning and
Labor." Sited at the corner of Green and Wright Streets at the heart of the campus, the statue is an iconic figure for the university and a popular backdrop for
student graduation photos. It is appreciated for its romantic, heraldic overtones and warmth of pose. The statue was removed from its site at the entrance to
the university for restoration in 2012 and was returned to its site in the spring of 2014.
</item 20>

<item 21>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 21>

<item 22>
Crucifixion of Jesus
Calvary as an English name for the place is derived from the Latin word for skull (calvaria), which is used in the Vulgate translation of "place of a skull",
the explanation given in all four Gospels of the Aramaic word Gûlgaltâ which was the name of the place where Jesus was crucified. The text does not indicate why
it was so designated, but several theories have been put forward. One is that as a place of public execution, Calvary may have been strewn with the skulls of
abandoned victims (which would be contrary to Jewish burial traditions, but not Roman). Another is that Calvary is named after a nearby cemetery (which is
consistent with both of the proposed modern sites). A third is that the name was derived from the physical contour, which would be more consistent with the
singular use of the word, i.e., the place of "a skull". While often referred to as "Mount Calvary", it was more likely a small hill or rocky knoll.
</item 22>

<item 23>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 23>

<item 24>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 24>

<item 25>
Hillsboro, Wisconsin
Hillsboro is a city in Vernon County, Wisconsin, United States. The population was 1,417 at the 2010 census. The city is located within the Town of Hillsboro.
Hillsboro is known as the Czech Capital of Wisconsin.
</item 25>

<item 26>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 26>

<item 27>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 27>

<item 28>
Vatican City
The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from
Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in
the general area the Romans called vaticanus ager,`` Vatican territory''.
</item 28>

<item 29>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 29>

<item 30>
Hillcrest High School (Springfield, Missouri)
Hillcrest High School is a high school located at 3319 N. Grant Avenue in Springfield, Missouri. Hillcrest High School is one of five public high schools in
Springfield Public Schools. It is located in the north part of Springfield. It was opened in 1958. As of 2015, there was an enrollment of 1,054 students, making
it the smallest of the five public high schools in Springfield.
</item 30>

<item 31>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 31>

<item 32>
Cathedral Basilica of Lima
The Basilica Cathedral of Lima, otherwise Lima Cathedral, is a Roman Catholic cathedral located in the Plaza Mayor of downtown Lima, Peru.  Construction began
in 1535, and the building has undergone many reconstructions and transformations since. It retains its colonial structure and facade. It is dedicated to St
John, Apostle and Evangelist.
</item 32>

<item 33>
Clay Hill, Alabama
Clay Hill, also spelled Clayhill, is an unincorporated community in Marengo County, Alabama, United States. Clay Hill was established prior to the American
Civil War. It had a post office at one time, but it no longer exists.
</item 33>

<item 34>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 34>

<item 35>
Cathedral of Saint Mary of the Immaculate Conception (Lafayette, Indiana)
The Cathedral of Saint Mary of the Immaculate Conception is the cathedral of the Roman Catholic Diocese of Lafayette in Indiana. It is located at 1207 Columbia
Street in Lafayette, Indiana. It is also a contributing property in the St. Mary Historic District.
</item 35>

<item 36>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 36>

<item 37>
Crestwood High School (Georgia)
Crestwood High School, on Colonel Drive (Dunwoody, Georgia, United States) in what is now known as Sandy Springs, opened in the Fall of 1972 to relieve
overcrowding at nearby Roswell High School and North Springs High School.
</item 37>

<item 38>
Modern display of the Confederate battle flag
The Confederate battle flag was raised over the State House on April 11, 1961 at the request of Representative John May, ostensibly as a part of opening
celebrations of the Confederate War Centennial, according to Dr. Daniel Hollis, an appointed member of the centennial commission. Many historians point out that
the appearance of the flag likely had a more nefarious purpose: to symbolize Southern defiance in the face of a burgeoning Civil Rights Movement. In March 1962,
lawmakers passed a resolution directing the flag be flown over the State House. As Time magazine later noted, the move was ``a states' - rights rebuff to
desegregation. ''
</item 38>

<item 39>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 39>

<item 40>
Cathedral of Chihuahua
The Metropolitan Cathedral Church of the Holy Cross, Our Lady of Regla, and St Francis of Assisi is the main ecclesiastical building of the Catholic Church in
Chihuahua, Chihuahua, Mexico. It is considered perhaps the finest example of colonial architecture in northern Mexico and dates from 1725. The cathedral is also
the seat of the Roman Catholic Archdiocese of Chihuahua. the archbishop was Constancio Miranda Weckmann.
</item 40>

<item 41>
Kathmandu
The Pashupatinath Temple is a famous 5th century Hindu temple dedicated to Lord Shiva (Pashupati). Located on the banks of the Bagmati River in the eastern part
of Kathmandu, Pashupatinath Temple is the oldest Hindu temple in Kathmandu. It served as the seat of national deity, Lord Pashupatinath, until Nepal was
secularized. However, a significant part of the temple was destroyed by Mughal invaders in the 14th century and little or nothing remains of the original
5th-century temple exterior. The temple as it stands today was built in the 19th century, although the image of the bull and the black four-headed image of
Pashupati are at least 300 years old. The temple is a UNESCO World Heritage Site. Shivaratri, or the night of Lord Shiva, is the most important festival that
takes place here, attracting thousands of devotees and sadhus.[citation needed]
</item 41>

<item 42>
Drexel Heights, Arizona
Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
</item 42>

<item 43>
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 43>

<item 44>
Mission San Luis Obispo de Tolosa
Father Serra sent an expedition down south to San Luis Obispo to start building the mission. On September 1, 1772, a cross was erected near San Luis Obispo
Creek and Father Junípero Serra celebrated the first mass, marking the site as the destination for yet another mission. However, briefly following the first
mass, Father Junípero Serra returned to San Diego and left the responsibility of the mission's construction to Father Jose Cavaller. Father Cavaller, five
soldiers, and two neophytes began building what is now Mission San Luis Obispo de Tolosa. Father Cavaller received help in the building of the Mission from the
local friendly tribe, the Chumash Indians. The Chumash helped construct palisades, which would serve as temporary buildings for the Mission. However, due to
several Indian tribes which were determined to get rid of European settlers, they set these buildings ablaze. Because of this, Father Cavaller was forced to
rebuild the buildings using adobe and tile structures.
</item 44>

<item 45>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 45>

<item 46>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 46>

<item 47>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 47>

<item 48>
Corona del Mar State Beach
Corona del Mar State Beach (Spanish for the Crown of the Sea) is a protected beach in the state park system of California, United States. It is located in
Corona del Mar, Newport Beach, and operated by the city of Newport Beach. The park was established in 1947.
</item 48>

<item 49>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 49>

<item 50>
Roxbury High Fort
Roxbury High Fort is a historic fort site on Beech Glen Street at Fort Avenue in the Roxbury neighborhood of Boston, Massachusetts. The site now contains a
small park and the Cochituate Standpipe, also known as Fort Hill Tower, built in 1869. The fort site was added to the National Register of Historic Places in
1973. The site inspired the name of the Fort Hill neighborhood which surrounds the area of the High Fort.
</item 50>
=== END ITEM id=facc99852cf1d75f ===

=== ITEM id=53533c43a9882720 ===
Gold sentences and facts:
Sentence 0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 0.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 0.1: Samuel Brannan was a San Francisco newspaper publisher and merchant.
  Fact 0.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 0.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 0.4: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 1: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 1.0: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 1.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 1.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 1.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 2: The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
  Fact 2.0: The climate of the United States varies due to differences in latitude and a range of geographic features, including mountains and deserts.
  Fact 2.1: West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US.
  Fact 2.2: West of the 100th meridian, the California coast has a Mediterranean climate.
  Fact 2.3: East of the 100th meridian, the climate is humid continental in the northern areas east through New England.
  Fact 2.4: East of the 100th meridian, the climate is humid subtropical in the Gulf and South Atlantic regions.
  Fact 2.5: Southern Florida is tropical.
  Fact 2.6: Hawaii is tropical.
  Fact 2.7: The US Virgin Islands are tropical.
  Fact 2.8: Higher-elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine.
  Fact 2.9: The West Coast areas in coastal Oregon and Washington have an oceanic climate.
  Fact 2.10: The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic.
  Fact 2.11: The southeast of Alaska (the Alaska Panhandle), the southwestern peninsula, and the Aleutian Islands have a subpolar oceanic climate.
Sentence 3: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 3.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 3.1: Sacramento was founded in 1848.
  Fact 3.2: Sacramento was founded around an embarcadero.
  Fact 3.3: John Sutter, Sr. constructed the embarcadero a few years prior to the founding of Sacramento.
  Fact 3.4: The embarcadero was at the confluence of the American and Sacramento Rivers.

Retrieved items:
<item 1>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 1>

<item 2>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 2>

<item 3>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 3>

<item 4>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 4>

<item 5>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 5>

<item 6>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 6>

<item 7>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 7>

<item 8>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 8>

<item 9>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 9>

<item 10>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 10>

<item 11>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 11>

<item 12>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 12>

<item 13>
Climate of the United States
The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th
meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the
climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is
tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The
West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is
largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
</item 13>

<item 14>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 14>

<item 15>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 15>

<item 16>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 16>

<item 17>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 17>

<item 18>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 18>

<item 19>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 19>

<item 20>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 20>
=== END ITEM id=53533c43a9882720 ===

=== ITEM id=37d86729886a11fc ===
Gold sentences and facts:
Sentence 0: Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants). The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010. From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated to Georgia.
  Fact 0.0: Richmond is not home to any major league professional sports teams.
  Fact 0.1: Since 2013, the Washington Redskins of the National Football League have held their summer training camp in Richmond.
  Fact 0.2: Richmond has several minor league sports.
  Fact 0.3: The Richmond Kickers play in the USL Professional Division, which is the third tier of American soccer.
  Fact 0.4: The Richmond Flying Squirrels play in the Class AA Eastern League of Minor League Baseball.
  Fact 0.5: The Richmond Flying Squirrels are an affiliate of the San Francisco Giants.
  Fact 0.6: The Richmond Kickers began playing in Richmond in 1993.
  Fact 0.7: The Richmond Kickers currently play at City Stadium.
  Fact 0.8: The Richmond Flying Squirrels opened their first season at The Diamond on April 15, 2010.
  Fact 0.9: From 1966 through 2008, Richmond was home to the Richmond Braves.
  Fact 0.10: The Richmond Braves were a AAA affiliate of the Atlanta Braves of Major League Baseball.
  Fact 0.11: The Richmond Braves franchise relocated to Georgia, ending its time in Richmond.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 1.1: Fort Hill is a National Historic Landmark.
  Fact 1.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.3: Fort Hill was the home of John C. Calhoun from 1825 to 1850.
  Fact 1.4: John C. Calhoun was a leading national politician of the period.
  Fact 1.5: Fort Hill is now a museum and library maintained in Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: Clemson University has 23,406 students.
  Fact 2.1: University of South Carolina has 34,618 students.
  Fact 2.2: Clemson University is located in Clemson.
  Fact 2.3: University of South Carolina is located in Columbia.
  Fact 2.4: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 2.5: University of South Carolina's school colors are Garnet and Black.
  Fact 2.6: Clemson University's nickname is Tigers.
  Fact 2.7: University of South Carolina's nickname is Gamecocks.
  Fact 2.8: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 2.9: University of South Carolina's mascot is Cocky.
  Fact 2.10: Clemson University has 5 national championships.
  Fact 2.11: University of South Carolina has 10 national championships.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries.
  Fact 3.1: In March's Super Tuesday, Kerry won the Minnesota caucuses.
  Fact 3.2: Dean had withdrawn from the race two weeks earlier.
  Fact 3.3: Dean won his home state of Vermont.
  Fact 3.4: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.5: Edwards failed to win a single state other than South Carolina.
  Fact 3.6: Edwards chose to withdraw from the presidential race.
  Fact 3.7: Sharpton followed suit a couple weeks later.
  Fact 3.8: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 1>

<item 2>
Richmond Arena
It served as the site of basketball games for the Spiders from 1954 through 1971, and was a "regional" home of the Virginia Squires of the American Basketball
Association during their first year in the Commonwealth. It also served as the site of the Southern Conference men's basketball championship tournament from
1955 through 1963. In addition to basketball, the 5,152-seat arena also played host to numerous exhibitions, concerts and professional wrestling and boxing
events. The largest crowd to ever see an event in the building was 6,022 for a Harlem Globetrotters game in 1955.
</item 2>

<item 3>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 3>

<item 4>
Raleigh, North Carolina
North Carolina State University is located in southwest Raleigh where the Wolfpack competes nationally in 24 intercollegiate varsity sports as a member of the
Atlantic Coast Conference. The university's football team plays in Carter-Finley Stadium, the third largest football stadium in North Carolina, while the men's
basketball team shares the PNC Arena with the Carolina Hurricanes hockey club. The Wolfpack women's basketball, volleyball, and gymnastics as well as men's
wrestling events are held on campus at Reynolds Coliseum. The men's baseball team plays at Doak Field.
</item 4>

<item 5>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 5>

<item 6>
2016 NCAA Division I Baseball Tournament
With each team winning a game in the championship series to force a winner - take - all Game 3, the tournament reached the maximum of 17 games for the first
time since 2003 when the finals expanded to best - of - three format (as opposed to a single, winner - take - all championship game). Coastal Carolina won the
deciding game, 4 - 3, becoming the first team since 1956 to win the title in its first CWS appearance. Coastal Carolina won six elimination games in NCAA
post-season play -- one in a Regional, three in the CWS double - elimination bracket, and two in the Championship Series. The runner - up, Arizona, won six
elimination games -- three in a Regional and three in the CWS double - elimination bracket, but lost their 7th, the last game of the Championship Series.
</item 6>

<item 7>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 7>

<item 8>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 8>

<item 9>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 9>

<item 10>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 10>
=== END ITEM id=37d86729886a11fc ===

=== ITEM id=50151749aa1b52f6 ===
Gold sentences and facts:
Sentence 0: Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
  Fact 0.0: Change of Heart is a 1978 album by Eric Carmen.
  Fact 0.1: Change of Heart was Eric Carmen's third solo LP.
  Fact 0.2: Change of Heart reached #137 on the Billboard album chart.
Sentence 1: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 1.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 1.1: The Definitive Collection compiles all the singles released by Eric Carmen.
  Fact 1.2: Eric Carmen is a singer-songwriter from Cleveland, Ohio.
  Fact 1.3: The Definitive Collection features five hits by the Raspberries.
  Fact 1.4: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 1.5: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 1.6: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 1.7: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52.
  Fact 2.4: Gold Hill is served by Old Beatty Ford Road.
  Fact 2.5: Gold was found in Gold Hill in the 19th century.
  Fact 2.6: Gold Hill is outside Salisbury.
Sentence 3: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 3.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 3.1: Cleveland had a population of 871 at the 2010 census.

Retrieved items:
<item 1>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 1>

<item 2>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 2>

<item 3>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 3>

<item 4>
Change of Heart (Eric Carmen album)
Change of Heart is a 1978 album by Eric Carmen. It was his third solo LP, and reached #137 on the "Billboard" album chart.
</item 4>

<item 5>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 5>

<item 6>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 6>

<item 7>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 7>

<item 8>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 8>

<item 9>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 9>

<item 10>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 10>
=== END ITEM id=50151749aa1b52f6 ===

=== ITEM id=dc2e0fd56778f80d ===
Gold sentences and facts:
Sentence 0: The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
  Fact 0.0: The Parramatta River is an intermediate tide dominated, drowned valley estuary.
  Fact 0.1: The Parramatta River is located in Sydney, New South Wales, Australia.
  Fact 0.2: The Parramatta River has an average depth, but the sentence gives no value.
  Fact 0.3: The Parramatta River is the main tributary of Sydney Harbour.
  Fact 0.4: Sydney Harbour is a branch of Port Jackson.
  Fact 0.5: The Lane Cove River is a secondary tributary of the Parramatta River.
  Fact 0.6: The Duck River is a secondary tributary of the Parramatta River.
  Fact 0.7: The Lane Cove and Duck rivers are smaller than the main tributary.
Sentence 1: Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
  Fact 1.0: Toongabbie Creek is an urban watercourse.
  Fact 1.1: Toongabbie Creek is part of the Parramatta River catchment.
  Fact 1.2: Toongabbie Creek is located in Greater Western Sydney, New South Wales, Australia.

Retrieved items:
<item 1>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 1>

<item 2>
Wolli Creek
Wolli Creek () is an urban watercourse of the Cooks River catchment located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 2>

<item 3>
Oxley River
Oxley River, a perennial river of the Tweed River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 3>

<item 4>
Cup and Saucer Creek
Cup and Saucer Creek, an urban watercourse of the Cooks River catchment, is located in the Canterbury-Bankstown region of Sydney, in New South Wales, Australia.
</item 4>

<item 5>
Toongabbie Creek
Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 5>

<item 6>
Darling Mills Creek
The Darling Mills Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 6>

<item 7>
Cabramatta Creek
Cabramatta Creek, an urban watercourse of the Georges River catchment, is located in the south-western region of Sydney, in New South Wales, Australia.
</item 7>

<item 8>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 8>

<item 9>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 9>

<item 10>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 10>
=== END ITEM id=dc2e0fd56778f80d ===

=== ITEM id=cf5080faa40f4d0d ===
Gold sentences and facts:
Sentence 0: The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is displayed in the Louvre Museum of Paris, France.
  Fact 0.0: The Allegory of Isabella d'Este's Coronation is a painting by Lorenzo Costa the Elder.
  Fact 0.1: Lorenzo Costa the Elder is an Italian Renaissance painter.
  Fact 0.2: The Allegory of Isabella d'Este's Coronation dates to about 1505-1506.
  Fact 0.3: The Allegory of Isabella d'Este's Coronation is displayed in the Louvre Museum of Paris, France.
Sentence 1: Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
  Fact 1.0: Lorenzo Costa the Younger lived from 1537 to 1583.
  Fact 1.1: Lorenzo Costa the Younger was an Italian painter of the Renaissance period.
  Fact 1.2: Lorenzo Costa the Younger was active in his native city of Mantua.

Retrieved items:
<item 1>
Allegory of Isabella d'Este's Coronation
The Allegory of Isabella d'Este's Coronation is a painting by the Italian Renaissance painter Lorenzo Costa the Elder, dating to about 1505-1506. It is
displayed in the Louvre Museum of Paris, France.
</item 1>

<item 2>
Delio Tessa
Delio Tessa (18 November 1886 – 21 September 1939) was an Italian poet from Milan. He is the most renowned writer in the Milanese dialect after Carlo Porta. The
originality of his poetry stands mostly in his expressionism and his satirical (both sad and ironical) way to depict Death. His masterpiece is "L'è el dì di
Mort, alegher!" ("It's the day of the Dead, be happy!", a collection of his lyrics, 1932). Stylistically, he uses massively "enjambements" and parentheticals;
he mixes Milanese dialect (a dialect of Western Lombard language spoken in the city and in the Hinterland) with Italian and foreign languages such as French and
English, making them rhyme, too.
</item 2>

<item 3>
The Crucifixion of St Julia
The Crucifixion of St Julia is a triptych by the Dutch painter Hieronymus Bosch. Like many Bosch paintings, the date of this work was long disputed, until
dendochronologic analysis assigned it to around 1497. It is housed at the Palazzo Ducale in Venice.
</item 3>

<item 4>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 4>

<item 5>
Holy Allegory
The Holy Allegory is a painting by the Italian Renaissance master Giovanni Bellini, dating from c. 1490 to 1500. It is in the Uffizi gallery in Florence, Italy.
</item 5>

<item 6>
Leonora Dori
Leonora Dori Galigaï (19 May 1568 – 8 July 1617) was a French courtier of Italian origin, an influential favourite of the French regent Marie de' Medici, mother
of King Louis XIII of France. Galigaï was married to Concino Concini, the later marquis and then marshal d'Ancre, during Marie's reign as Queen Mother and
Regent of France.
</item 6>

<item 7>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 7>

<item 8>
Artaserse (Vinci)
Artaserse is an opera ("dramma per musica") in three acts composed by Leonardo Vinci to an Italian libretto by Metastasio. This was the first of many musical
settings of arguably Metastasio's most popular libretto, and Vinci and Metastasio were known to have collaborated closely for the world premiere of the opera in
Rome. This was the last opera Vinci composed before his death, and also considered to be his masterpiece, and is known among baroque opera enthusiasts for its
florid vocal lines and taxing tessituras. It premiered during the carnival season on 4 February 1730 at the Teatro delle Dame in Rome. As women were banned from
the opera stage in Rome in the 18th century, all the female roles in the original production were taken up by castrati. However, subsequent 18th-century
productions outside Rome included women in the cast.
</item 8>

<item 9>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 9>

<item 10>
Marsuppini Coronation
The Marsuppini Coronation is a painting of the Coronation of the Virgin by the Italian Renaissance painter Filippo Lippi, dating to after 1444. It is in the
Pinacoteca Vaticana, Rome.
</item 10>
=== END ITEM id=cf5080faa40f4d0d ===
