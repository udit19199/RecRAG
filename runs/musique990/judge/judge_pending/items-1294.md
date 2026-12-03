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

This file has 2 items.

=== ITEM id=e41a58eedca6de68 ===
Gold sentences and facts:
Sentence 0: Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore. The album includes funk, rock and jazz. Moore's line-up for "Flyin' the Koop" is in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
  Fact 0.0: Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore.
  Fact 0.1: Flyin' the Koop includes funk, rock and jazz.
  Fact 0.2: Moore's line-up for "Flyin' the Koop" is in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
Sentence 1: III is Stanton Moore's third studio solo album released 2006. As each of Moore's solo albums have had unique character, "III" features keyboardist Robert Walter and guitarist Will Bernard for a 1970s-like soul funk with a "sense of authenticity" as "artists who live it."
  Fact 1.0: III is Stanton Moore's third studio solo album.
  Fact 1.1: III was released in 2006.
  Fact 1.2: Each of Stanton Moore's solo albums has had a unique character.
  Fact 1.3: III features keyboardist Robert Walter.
  Fact 1.4: III features guitarist Will Bernard.
  Fact 1.5: III features a 1970s-like soul funk with a "sense of authenticity" as "artists who live it."
Sentence 2: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 2.0: Brazilians of at least partial African heritage make up a large percentage of the population.
  Fact 2.1: Few blacks have been elected as politicians.
  Fact 2.2: The city of Salvador, Bahia is 80% people of color.
  Fact 2.3: Voters have not elected a mayor of color in Salvador, Bahia.
  Fact 2.4: Journalists say US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 2.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 2.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 2.7: New Orleans elected its first black mayor in the 1970s.
  Fact 2.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.

Retrieved items:
<item 1>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 1>

<item 2>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 2>

<item 3>
Multiracial Americans
Racial discrimination continued to be enacted in new laws in the 20th century, for instance the one-drop rule was enacted in Virginia's 1924 Racial Integrity
Law and in other southern states, in part influenced by the popularity of eugenics and ideas of racial purity. People buried fading memories that many whites
had multiracial ancestry. Many families were multiracial. Similar laws had been proposed but not passed in the late nineteenth century in South Carolina and
Virginia, for instance. After regaining political power in Southern states by disenfranchising blacks, white Democrats passed laws to impose Jim Crow and racial
segregation to restore white supremacy. They maintained these until forced to change in the 1960s and after by enforcement of federal legislation authorizing
oversight of practices to protect the constitutional rights of African Americans and other minority citizens.
</item 3>

<item 4>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 4>

<item 5>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 5>

<item 6>
William Cooper Nell
William Cooper Nell (December 16, 1816 – May 25, 1874) was an African-American abolitionist, journalist, publisher, author, and civil servant of Boston,
Massachusetts, who worked for integration of schools and public facilities in the state. Writing for abolitionist newspapers "The Liberator" and "The North
Star", he helped publicize the anti-slavery cause. He published the "North Star" from 1847 to 18xx, moving temporarily to Rochester, New York.
</item 6>

<item 7>
Jerome Quinn
Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board
of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
</item 7>

<item 8>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 8>

<item 9>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 9>

<item 10>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 10>

<item 11>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 11>

<item 12>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 12>

<item 13>
Frank Orren Lowden
Frank Orren Lowden (January 26, 1861 – March 20, 1943) was a Republican Party politician who served as the 25th Governor of Illinois and as a United States
Representative from Illinois. He was also a candidate for the Republican presidential nominations in 1920 and 1928.
</item 13>

<item 14>
Poor People's Campaign
The SCLC announced the campaign on December 4, 1967. King delivered a speech which identified ``a kind of social insanity which could lead to national ruin.
''In January 1968, the SCLC created and distributed an`` Economic Fact Sheet'' with statistics explaining why the campaign was necessary. King avoided providing
specific details about the campaign and attempted to redirect media attention to the values at stake. The Poor People's Campaign held firm to the movement's
commitment to non-violence. ``We are custodians of the philosophy of non-violence, ''said King at a press conference.`` And it has worked''. King originally
wanted the Poor People's Campaign to start in Quitman County, Mississippi because of the intense and visible economic disparity there.
</item 14>

<item 15>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 15>

<item 16>
Daniel Poling
Daniel Joseph Poling (born October 3, 1954 in Parkersburg, West Virginia) is an American politician and a Democratic member of the West Virginia House of
Delegates representing District 10 since his January 2007 appointment by West Virginia Governor Joe Manchin to fill the vacancy caused by the resignation of
Representative J. D. Beane.
</item 16>

<item 17>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 17>

<item 18>
Oak Lawn, Illinois
Oak Lawn is a suburb of Chicago, located southwest of the city. It shares borders with the city in two areas, but is surrounded mostly by other suburbs.
</item 18>

<item 19>
Michael F. Flaherty
Michael F. Flaherty (born 1969) is an at-large member of the Boston City Council. Flaherty is a member of the United States Democratic Party. He was elected
Boston City Council Vice President in 2001 and Boston City Council President from 2002 to 2006.
</item 19>

<item 20>
Vangjush Dako
Vangjush Dako is the current mayor of the city of Durrës, Albania. He was elected to the post following the February 2007 local elections. He is a member of the
Socialist Party of Albania.
</item 20>

<item 21>
Capital punishment in Illinois
Democratic Governor Pat Quinn signed legislation on March 9, 2011 to abolish the death penalty in Illinois to go into effect July 1, 2011, and commuted the
death sentences of the fifteen inmates on Illinois' death row to life imprisonment. Quinn was criticized for signing the bill after saying that he supported the
death penalty during the 2010 gubernatorial campaign after which he defeated the Republican candidate with 50.4% of the vote.
</item 21>

<item 22>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 22>

<item 23>
2017 Atlantic City mayoral election
The 2017 Atlantic City mayoral election was held on November 7, 2017 to elect the Mayor of Atlantic City, New Jersey. Primary elections were held on June 6.
Incumbent Republican Don Guardian lost re-election to a second term to Democratic city councilman Frank Gilliam.
</item 23>

<item 24>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 24>

<item 25>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 25>

<item 26>
Frank Kubatzki
Frank Kubatzki (May 12, 1877 – ?) was an American blacksmith from Milwaukee who served three terms as a Democratic member of the Wisconsin State Assembly
representing the 8th Milwaukee County District (8th Ward of the City of Milwaukee).
</item 26>

<item 27>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 27>

<item 28>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 28>

<item 29>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 29>

<item 30>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 30>

<item 31>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 31>

<item 32>
Springfield, Illinois
Kaskaskia was the first capital of the Illinois Territory from its organization in 1809, continuing through statehood in 1818, and through the first year as a
state in 1819. Vandalia was the second state capital of Illinois from 1819 to 1839. Springfield became the third and current capital of Illinois in 1839. The
designation was largely due to the efforts of Abraham Lincoln and his associates; nicknamed the ``Long Nine ''for their combined height of 54 feet (16 m).
</item 32>

<item 33>
Steven Zirnkilton
Steven M. Zirnkilton (born Stephen Morgan Zirnkilton; August 18, 1958) is an American voice - over actor and former politician from Maine. Zirnkilton is known
for providing the opening narration of all US shows in the Law & Order franchise. He received the job after he was originally hired by series creator Dick Wolf
for a small part on Law & Order.
</item 33>

<item 34>
Bryan Bickell
Bryan Bickell (born March 9, 1986) is a Canadian retired professional ice hockey player who played for the Chicago Blackhawks and the Carolina Hurricanes of the
National Hockey League (NHL). He won the Stanley Cup with the Chicago Blackhawks in 2013 and 2015, and played in four early playoff games during the team's run
to the 2010 Stanley Cup championship. Bickell spent nearly 10 years with the Blackhawks organization before being traded to the Hurricanes before the season. He
was diagnosed with multiple sclerosis later that year and retired from playing hockey at the end of the season.
</item 34>

<item 35>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 35>

<item 36>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 36>

<item 37>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 37>

<item 38>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 38>

<item 39>
Michael P. McAuliffe
Michael P. McAuliffe (born December 7, 1963) is a former Republican member of the Illinois House of Representatives, representing the 20th district in
northwestern Chicago. He was first appointed in 1997, following the death of his father, Roger McAuliffe; between them, the McAuliffes represented northwestern
Chicago for 46 years. On June 17, 2019, McAuliffe resigned from the Illinois House of Representatives. He was the only Republican to represent a significant
portion of Chicago in the Illinois General Assembly. On June 29, 2019, Republican Bradley Stephens, the Mayor of Rosemont, was appointed to succeed McAuliffe.
</item 39>

<item 40>
Dan Reitz
Dan Reitz (born 1954) is a former Democratic member of the Illinois House of Representatives, representing the 116th District from his July 23, 1997 appointment
until he stepped down in May 2011. Jerry Costello II was appointed to serve the remainder of Reitz's term.
</item 40>

<item 41>
Jim Cornelison
James Cornelison (born June 20, 1964) is a professional singer who sings ``The Star - Spangled Banner ''and`` O Canada'' at the beginning of home games for the
Chicago Blackhawks and he is accompanied by organist Frank Pellico. Cornelison started singing the anthem for the Blackhawks part - time in 1996; he has been
singing the national anthem for the Blackhawks full - time since 2007. He has also performed the anthem before Chicago Bears home games at Soldier Field during
the 2010 - 11 NFL playoffs, as well as the 2011 season opener against the Atlanta Falcons, which fell on the tenth anniversary of the September 11 attacks.
</item 41>

<item 42>
Grant Park, Atlanta
Grant Park was established in 1883 when Lemuel P. Grant, a successful engineer and businessman, gave the city of Atlanta 100 acres (40 ha) in the newly
developed ``suburb ''where he lived. In 1890, the city acquired another 44 acres (18 ha) for the park and appointed its first park commissioner, Sidney Root. In
1903, the Olmsted Brothers (sons of Frederick Law Olmsted) were hired to create a plan for the park. The original park included a lake, named Lake Abana, to
handle storm - water runoff.
</item 42>

<item 43>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 43>

<item 44>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 44>

<item 45>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 45>

<item 46>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 46>

<item 47>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 47>

<item 48>
Al Bell
Al Bell (born Alvertis Isbell, March 15, 1940) is an American record producer, songwriter, and record executive. He is best known as having been an executive
and co-owner of Stax Records, based in Memphis, Tennessee, during the latter half of the label's 19-year existence.
</item 48>

<item 49>
Mexico City
The politics pursued by the administrations of heads of government in Mexico City since the second half of the 20th century have usually been more liberal than
those of the rest of the country, whether with the support of the federal government—as was the case with the approval of several comprehensive environmental
laws in the 1980s—or through laws recently approved by the Legislative Assembly. In April of the same year, the Legislative Assembly expanded provisions on
abortions, becoming the first federal entity to expand abortion in Mexico beyond cases of rape and economic reasons, to permit it regardless of the reason
should the mother request it before the twelfth week of pregnancy. In December 2009, the Federal District became the first city in Latin America, and one of
very few in the world, to legalize same-sex marriage.
</item 49>

<item 50>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 50>

<item 51>
Raeanne Presley
Raeanne Presley is an American politician of the Republican Party, having served four terms as Mayor of Branson, Missouri. Presley had previously served as an
alderman in Branson, and had lost an election for mayor to Lou Schaeffer in the mid-1990s. She was defeated for re-election in 2015 by the current mayor, Karen
Best.
</item 51>

<item 52>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 52>

<item 53>
House music
Club play from pioneering Chicago DJs such as Hardy and Lil Louis, local dance music record shops such as Importes, State Street Records, Loop Records,
Gramaphone Records and the popular Hot Mix 5 shows on radio station WBMX-FM helped popularize house music in Chicago. Later, visiting DJs & producers from
Detroit fell into the genre. Trax Records and DJ International Records, Chicago labels with wider distribution, helped popularize house music inside and outside
of Chicago. One 1986 house tune called "Move Your Body" by Marshall Jefferson, taken from the appropriately titled "The House Music Anthem" EP, became a big hit
in Chicago and eventually worldwide. By 1986, UK labels were releasing house music by Chicago acts, and by 1987 house tracks by Chicago DJs and producers were
appearing on and topping the UK music chart. By this time, house music released by Chicago-based labels was considered a must-play in clubs.
</item 53>

<item 54>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 54>

<item 55>
Charlotte Golar Richie
Charlotte Golar Richie (born December 11, 1958 in Brooklyn) serves as the senior vice president for public policy, advocacy and government relations for
YouthBuild USA. She was a candidate for the mayor of Boston in the 2013 election. As of 2014, she is one of the three Commissioners of the Massachusetts
Commission Against Discrimination.
</item 55>

<item 56>
Detroit
Over a 60-year period, white flight occurred in the city. According to an estimate of the Michigan Metropolitan Information Center, from 2008 to 2009 the
percentage of non-Hispanic White residents increased from 8.4% to 13.3%. Some empty nesters and many younger White people moved into the city while many African
Americans moved to the suburbs.
</item 56>

<item 57>
Charles E. Jefferson
Charles E. Jefferson is a former Democratic member of the Illinois House of Representatives, who represented the 67th District from April 2001 to July 2014. He
served as Assistant Majority Leader. He resigned from the Illinois House of Representatives July 1, 2014. He was a member of the Winnebago County Board prior to
serving as a State Representative.
</item 57>

<item 58>
List of mayors of Willoughby
This is a list of the Mayors of Willoughby City Council and its predecessors, a local government area of New South Wales, Australia. The official title of
Mayors while holding office is: His/Her Worship The Mayor of Willoughby. First incorporated on 23 October 1865 as the Municipality of Willoughby, the council
first met to elect six Aldermen and two Auditors on 16 December 1865, in the house of James Harris French and the first Chairman, James William Bligh, was
elected on 1 January 1866. With the enactment of the "Municipalities Act, 1867" the title of Chairman was changed to "Mayor".
</item 58>

<item 59>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 59>

<item 60>
James Hannell
James Hannell (1 December 1813 – 31 December 1876) was an auctioneer, publican, and Australian politician elected as a member of the New South Wales Legislative
Assembly, the first Mayor of Newcastle, and the first Mayor of Wickham.
</item 60>

<item 61>
Pinckneyville, Illinois
Pinckneyville is a city in and the county seat of Perry County, Illinois, United States. The population was 5,464 at the 2000 census. It is named for Charles
Cotesworth Pinckney, an early American diplomat and presidential candidate.
</item 61>

<item 62>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 62>

<item 63>
2013 Dunedin mayoral election
The 2013 Dunedin mayoral election was held on Saturday, 12 October 2013 and was conducted under the single transferable voting system. Dave Cull, Dunedin's 57th
mayor, was re-elected after seeing off eight challengers.
</item 63>

<item 64>
2017 New York City mayoral election
An election for Mayor of New York City was held on November 7, 2017. Bill de Blasio, the incumbent mayor, won re-election to a second term.
</item 64>

<item 65>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 65>

<item 66>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 66>

<item 67>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 67>

<item 68>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 68>

<item 69>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 69>

<item 70>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 70>

<item 71>
Bob Irvin
Bob Irvin was an early leader of the modern Republican Party in Georgia in the United States. He served in the Georgia House of Representatives in the 1970s and
again in the 1990s. He was the House Republican Leader. He ran unsuccessfully for the United States Senate in 2002, losing to Saxby Chambliss. He attracted
attention in early 2005 by publicly calling for Ralph Reed to withdraw from the race for Lieutenant Governor of Georgia.
</item 71>

<item 72>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 72>

<item 73>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 73>

<item 74>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 74>

<item 75>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 75>

<item 76>
Sam A. LeBlanc III
Samuel Albert LeBlanc, III (born November 12, 1938), is a lawyer from St. Francisville in West Feliciana Parish, Louisiana, who is a Democratic former member of
the Louisiana House of Representatives for District 86 in Jefferson and Orleans parishes. His legislative tenure from 1972 to 1980 corresponded with the first
two terms of Governor Edwin Edwards.
</item 76>

<item 77>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 77>

<item 78>
African-American candidates for President of the United States
In 1888 Frederick Douglass was invited to speak at the Republican National Convention. Afterward during the roll call vote, he received one vote, so was
nominally a candidate for the presidency. In those years, the candidates for the presidency and vice presidency were chosen by state representatives voting at
the nominating convention. Many decisions were made by negotiations of state and party leaders ``behind closed doors. ''Douglass was not a serious candidate in
contemporary terms.
</item 78>

<item 79>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 79>

<item 80>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 80>

<item 81>
Ella Grasso
Ella Tambussi Grasso (May 10, 1919 – February 5, 1981) was an American politician and member of the Democratic Party who served as the 83rd Governor of
Connecticut from January 8, 1975, to December 31, 1980. She was the first woman elected to this office and the first woman to be elected governor of a U.S.
state without having been the spouse or widow of a former governor. She resigned as Governor due to her battle with ovarian cancer.
</item 81>

<item 82>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 82>

<item 83>
Emil Mrkonic
Emil Mrkonic (July 26, 1927 – November 23, 2002) was a former Democratic member of the Pennsylvania House of Representatives.
</item 83>

<item 84>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over
one million votes. In recent years, many commentators have seen Schwarzenegger as moving away from the right and towards the center of the political spectrum.
After hearing a speech by Schwarzenegger at the 2006 Martin Luther King, Jr. breakfast, San Francisco mayor Gavin Newsom said that, "[H]e's becoming a Democrat
[… H]e's running back, not even to the center. I would say center-left".
</item 84>

<item 85>
The Ilona Massey Show
The Ilona Massey Show was a DuMont Television Network variety show hosted by actress Ilona Massey and featuring musician Irving Fields. Massey sang on a set
built to resemble a nightclub. The show aired Mondays from November 1, 1954, to January 3, 1955 for a total of 10 episodes.
</item 85>

<item 86>
List of governors of Alabama
Governor of Alabama Seal of the Governor Standard of the Governor Incumbent Kay Ivey since April 10, 2017 Style Governor (informal) The Honorable (formal)
Status Head of State Head of Government Residence Alabama Governor's Mansion Term length Four years, renewable once Precursor Governor of Alabama Territory
Inaugural holder William Wyatt Bibb Formation December 14, 1819 (198 years ago) (1819 - 12 - 14) Deputy Lieutenant Governor of Alabama Salary $119,950 (2013)
Website http://www.governor.state.al.us
</item 86>

<item 87>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 87>

<item 88>
Marvin Felix Camillo
Marvin Felix Camillo (born 1937, Newark, New Jersey – January 22, 1988, La Rochelle, France) was an American theater director and actor, noted for his founding
of The Family theater company, a group in New York largely made up of ex-convicts.
</item 88>

<item 89>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 89>

<item 90>
Jean Pelletier
Jean Pelletier, (; February 21, 1935 – January 10, 2009) was a Canadian politician who served as the 37th mayor of Quebec City, Chief of Staff in the Prime
Minister's Office, and chairman of Via Rail. He was a leading organizer of the Liberal Party of Canada.
</item 90>

<item 91>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 91>

<item 92>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 92>

<item 93>
Dreams from My Father
Dreams from My Father: A Story of Race and Inheritance (1995) is a memoir by Barack Obama, who was elected as U.S. President in 2008. It explores events of his
early years, up until his entry into law school in 1988. Obama published the memoir in July 1995, when he was starting his political campaign for Illinois
Senate. He had been elected as the first African - American president of the Harvard Law Review in 1990. According to The New York Times, Obama modeled Dreams
from My Father on Ralph Ellison's novel Invisible Man.
</item 93>

<item 94>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 94>

<item 95>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over 1
million votes. Around this time, many commentators saw Schwarzenegger as moving away from the right and towards the center of the political spectrum. After
hearing a speech by Schwarzenegger at the 2006 Martin Luther King Jr. breakfast, San Francisco mayor Gavin Newsom said that "[H]e's becoming a Democrat [...
H]e's running back, not even to the center. I would say center-left".
</item 95>

<item 96>
2017 Raleigh mayoral election
The biennial nonpartisan election for the Mayor of Raleigh, North Carolina was held on Tuesday, Oct. 10, 2017. As no candidate won a majority of the vote in the
first round, a runoff was held on November 7, 2017, as requested by the second - place finisher, Charles Francis. Incumbent Mayor Nancy McFarlane defeated
Francis in the runoff, winning a fourth term in office.
</item 96>

<item 97>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 97>

<item 98>
Careen M. Gordon
Careen M. Gordon is a former Democratic member of the Illinois House of Representatives who served as a representative from the 75th district from her
appointment in December 2003 until leaving office in January 2011.
</item 98>

<item 99>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 99>

<item 100>
Rita Mayfield
Rita Mayfield is a member of the Illinois House of Representatives who has represented the 60th district since July 2010 after her appointment to complete the
term of State Representative Eddie Washington who died of a heart attack the month before.
</item 100>
=== END ITEM id=e41a58eedca6de68 ===

=== ITEM id=7d017cc85b538047 ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Neighboring districts, listed clockwise from the west, are Anhalt-Bitterfeld, Dessau-Roßlau, Potsdam-Mittelmark, Teltow-Fläming, Elbe-Elster and Nordsachsen.
  Fact 0.2: Dessau-Roßlau is a district-free city.
  Fact 0.3: Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster are districts in Brandenburg.
  Fact 0.4: Nordsachsen is a district in the Free State of Saxony.
Sentence 1: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 1.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 1.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 1.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 1.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 1.4: Special attention is given to the assertion that Luther, some three hundred years before the 1854 dogmatization of the Immaculate Conception by Pope Pius IX, was a firm adherent of that view.
  Fact 1.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 1.6: The Immaculate Conception was undefined in the Church at that time.
  Fact 1.7: The others maintain that Luther kept maintaining the sinlessness of Mary throughout her life.
  Fact 1.8: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 1.9: Luther later stated that the Bible did not say anything about the Assumption and he stopped celebrating its feast.
  Fact 1.10: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 1.11: Luther preached, taught, and argued about the veneration of Mary throughout his career as a priest-professor-reformer.
  Fact 1.12: Luther's veneration of Mary ranged in verbosity from childlike piety to sophisticated polemics.
  Fact 1.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 1.14: While revering Mary, Luther came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 1.15: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 1.16: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation came to incorporate complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation came to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Other factors included the Western Schism that eroded loyalty to the Papacy.
  Fact 2.10: Other factors included the perceived corruption of the Roman Curia.
  Fact 2.11: Other factors included the impact of humanism.
  Fact 2.12: Other factors included the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained (hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being recognized as worthy of being ordained just before their ordination as permanent deacons.
  Fact 3.0: Candidacy is a rite which takes place during Roman Catholic seminary formation.
  Fact 3.1: Through Candidacy, the Church recognizes the seminarian as worthy of being ordained.
  Fact 3.2: A seminarian who goes through Candidacy becomes a 'candidate' for ordination to the priesthood.
  Fact 3.3: Permanent deacons in the Roman Catholic Church also go through Candidacy.
  Fact 3.4: Permanent deacons are recognized as worthy of being ordained through Candidacy just before their ordination as permanent deacons.

Retrieved items:
<item 1>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 1>

<item 2>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 2>

<item 3>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 3>

<item 4>
Marian reforms
The Marian reforms of 107 BC were a group of military reforms initiated by Gaius Marius, a statesman and general of the Roman Republic.
</item 4>

<item 5>
Martyrs' Shrine
The Martyrs' Shrine is a Roman Catholic church in Midland, Ontario, Canada, which is consecrated to the memory of the Canadian Martyrs, six Jesuit Martyrs and
two lay persons from the mission of Sainte-Marie among the Hurons. It is one of nine national shrines in Canada, including, among others, St. Joseph's Oratory
in Montreal and the Basilica of Sainte-Anne-de-Beaupré.
</item 5>

<item 6>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 6>

<item 7>
Mary, mother of Jesus
Protestants in general reject the veneration and invocation of the Saints.:1174 Protestants typically hold that Mary was the mother of Jesus, but was an
ordinary woman devoted to God. Therefore, there is virtually no Marian veneration, Marian feasts, Marian pilgrimages, Marian art, Marian music or Marian
spirituality in today's Protestant communities. Within these views, Roman Catholic beliefs and practices are at times rejected, e.g., theologian Karl Barth
wrote that "the heresy of the Catholic Church is its Mariology".
</item 7>

<item 8>
Candidacy
Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained
(hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being
recognized as worthy of being ordained just before their ordination as permanent deacons.
</item 8>

<item 9>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 9>

<item 10>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 10>
=== END ITEM id=7d017cc85b538047 ===
