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

This file has 8 items.

=== ITEM id=1d0a19a2700be2d6 ===
Gold sentences and facts:
Sentence 0: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 0.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 0.1: The city of San Diego has a land area of 372.1 square miles (963.7 km2).
  Fact 0.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 0.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 0.4: The San Diego urban area is the third-largest urban area in California, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 0.5: The Los Angeles metropolitan area, the San Francisco metropolitan area, and the Riverside–San Bernardino area form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 0.6: Those larger metropolitan areas have a total population of 3,095,313 at the 2010 census.
Sentence 1: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 1.0: Pathology is an American death metal band from San Diego, California.
  Fact 1.1: Pathology was formed in 2006.
  Fact 1.2: Pathology was formed by drummer Dave Astor.
  Fact 1.3: Dave Astor was previously with The Locust.
  Fact 1.4: Dave Astor was previously with Cattle Decapitation.
  Fact 1.5: Pathology was signed to Victory Records for an over three-year period.
  Fact 1.6: Pathology is now signed to Sevared Records.
  Fact 1.7: Sevared Records is an independent New York-based death metal label.
Sentence 2: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 2.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 2.1: Papa Roach was formed in 1993.
  Fact 2.2: The original lineup of Papa Roach included lead vocalist Jacoby Shaddix.
  Fact 2.3: The original lineup of Papa Roach included guitarist Jerry Horton.
  Fact 2.4: The original lineup of Papa Roach included drummer Dave Buckner.
  Fact 2.5: The original lineup of Papa Roach included bassist Will James.
  Fact 2.6: The original lineup of Papa Roach included trombonist Ben Luther.
Sentence 3: Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to date.
  Fact 3.0: Infest is the second studio album by Papa Roach.
  Fact 3.1: Infest is the major-label debut of Papa Roach.
  Fact 3.2: Infest was released on April 25, 2000 through DreamWorks Records.
  Fact 3.3: Infest became the 20th highest-selling album of 2000 in the United States.
  Fact 3.4: The sound of Infest is nu metal and rap metal.
  Fact 3.5: Many of the songs on Infest contain rapping and hip hop influences.
  Fact 3.6: Infest was certified 3× Platinum in the U.S. on July 18, 2001.
  Fact 3.7: Infest peaked at 5 on the Billboard 200 chart.
  Fact 3.8: Infest earned Papa Roach a Grammy nomination for Best New Artist.
  Fact 3.9: Infest has sold more than seven million copies worldwide.
  Fact 3.10: Infest has sold three million copies in the U.S.
  Fact 3.11: Infest is Papa Roach's best-selling album to date.

Retrieved items:
<item 1>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 1>

<item 2>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 2>

<item 3>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 3>

<item 4>
Orpheus Club of Philadelphia
The Orpheus Club is a men's singing club based in Philadelphia, the largest city in the state of Pennsylvania, United States, and is the oldest of its kind in
the United States. It was founded on December 7, 1872, when twenty-two members performed at the Musical Fund Hall on Locust Street in Philadelphia.
</item 4>

<item 5>
Tenement (band)
Tenement is a three piece rock band from Appleton, Wisconsin formed in 2006. They are often associated with the American hardcore punk scene. Their recorded
output has been described as everything from "noise pop" to "fuzz punk", while in a live setting they are often known for experimentation, improvisation, and
high-energy performance. The visual art of singer/guitarist Amos Pitsch is associated with most of their records, as well as several records by other notable
punk and hardcore bands. In 2016, they were included in "Rolling Stone's" "10 Great Modern Punk Bands".
</item 5>

<item 6>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 6>

<item 7>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 7>

<item 8>
Black Death
The most widely accepted estimate for the Middle East, including Iraq, Iran and Syria, during this time, is for a death rate of about a third. The Black Death
killed about 40% of Egypt's population. Half of Paris's population of 100,000 people died. In Italy, the population of Florence was reduced from 110–120
thousand inhabitants in 1338 down to 50 thousand in 1351. At least 60% of the population of Hamburg and Bremen perished, and a similar percentage of Londoners
may have died from the disease as well. Interestingly while contemporary reports account of mass burial pits being created in response to the large numbers of
dead, recent scientific investigations of a burial pit in Central London found well-preserved individuals to be buried in isolated, evenly spaced graves,
suggesting at least some pre-planning and Christian burials at this time. Before 1350, there were about 170,000 settlements in Germany, and this was reduced by
nearly 40,000 by 1450.
</item 8>

<item 9>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 9>

<item 10>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 10>
=== END ITEM id=1d0a19a2700be2d6 ===

=== ITEM id=4c67dcbb7d985a50 ===
Gold sentences and facts:
Sentence 0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville. Previously she taught for Max the Mutt Animation School in Toronto. She will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
  Fact 0.0: Turner is currently a professor for the Classical Animation program at Sheridan College in Oakville.
  Fact 0.1: Turner previously taught for Max the Mutt Animation School in Toronto.
  Fact 0.2: Turner will teach the fifth year of the Animex (Animation Exploration) workshop at Visual Arts Brampton Creative Studio.
Sentence 1: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment. Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the first one in the franchise to be computer-animated.
  Fact 1.0: Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film.
  Fact 1.1: Care Bears: Journey to Joke-a-lot was produced by Nelvana Limited.
  Fact 1.2: Care Bears: Journey to Joke-a-lot was released by Lions Gate Home Entertainment.
  Fact 1.3: Care Bears: Journey to Joke-a-lot was directed by Mike Fallows.
  Fact 1.4: Care Bears: Journey to Joke-a-lot was written by Jeffrey Alan Schecter.
  Fact 1.5: Care Bears: Journey to Joke-a-lot was the fourth film to star the Care Bears.
  Fact 1.6: Care Bears: Journey to Joke-a-lot was the first Care Bears film in 17 years.
  Fact 1.7: Care Bears: Journey to Joke-a-lot was the first film in the Care Bears franchise to be computer-animated.
Sentence 2: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open air terminal, Gray Line Terminal.
  Fact 2.0: The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada.
  Fact 2.1: The Toronto Coach Terminal is located at 610 Bay Street, in the city's Downtown.
  Fact 2.2: The Toronto Coach Terminal is owned by Toronto Coach Terminal Inc.
  Fact 2.3: Toronto Coach Terminal Inc. is a wholly owned subsidiary of the Toronto Transit Commission (TTC).
  Fact 2.4: The TTC managed the Toronto Coach Terminal directly until July 8, 2012.
  Fact 2.5: On July 8, 2012, the Toronto Coach Terminal was leased out in its entirety to bus lines Coach Canada and Greyhound Canada.
  Fact 2.6: The lease of the Toronto Coach Terminal to Coach Canada and Greyhound Canada was for $1.2 million annually.
  Fact 2.7: The Toronto Coach Terminal opened in 1931 as the Gray Coach Terminal.
  Fact 2.8: The Gray Coach Terminal was an Art Deco style terminal.
  Fact 2.9: The Gray Coach Terminal was home base for Gray Coach, an interurban bus service then owned by the TTC.
  Fact 2.10: The Gray Coach Terminal replaced an earlier open air terminal, Gray Line Terminal.

Retrieved items:
<item 1>
Ssangnim-dong
The headquarters of South Korean food company CJ Cheil Jedang is located in the CJ Cheiljedang Building near the Dongdaemun History & Culture Park Station.
</item 1>

<item 2>
Build-A-Bear Workshop
Build - A-Bear Workshop was founded by Maxine Clark in 1997, with its first store in the Saint Louis Galleria. By 2010, the store had sold over 50 million bears
and had over 400 stores in operation worldwide in Australia, Bahrain, Canada, Denmark, Germany, Ireland, Japan, Kuwait, Mexico, Norway, Qatar, Singapore, South
Africa, Sweden, Thailand, Turkey, the United Arab Emirates, and the United Kingdom. The chain also originally had at least one store in Brazil and one in Oman,
but both have since closed for reasons undisclosed.
</item 2>

<item 3>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 3>

<item 4>
James A. Farley Building
The James A. Farley Building is the main United States Postal Service building in New York City. It is located in Midtown Manhattan and was built along with the
original Pennsylvania Station in 1912. The building is famous for bearing the United States Postal Service creed: "Neither snow nor rain nor heat nor gloom of
night stays these couriers from the swift completion of their appointed rounds."
</item 4>

<item 5>
Teri Byrne
Byrne grew up in Atlanta and spent a lot of time in the stables in which her father raised Arabian horses. She devoted much of her time to speaking out against
cruelty to animals and the inhumane treatment of greyhounds and saddlebred horses. Byrne later graduated from Arizona State University with Honors in
Communication.
</item 5>

<item 6>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 6>

<item 7>
New York City
New York City's public bus fleet is the largest in North America, and the Port Authority Bus Terminal, the main intercity bus terminal of the city, serves 7,000
buses and 200,000 commuters daily, making it the busiest bus station in the world.
</item 7>

<item 8>
John Deere World Headquarters
The John Deere World Headquarters is a complex of four buildings located on 1,400 acres (5.7 km²) of land at One John Deere Place, Moline, Illinois, United
States. The complex serves as corporate headquarters for John Deere.
</item 8>

<item 9>
Exit 57
Exit 57 is a 30-minute sketch comedy series that aired on the American television channel Comedy Central from 1995 to 1996; its cast was composed of comedians
Amy Sedaris, Paul Dinello, Stephen Colbert, Jodi Lennon, and Mitch Rouse, all of whom had previously studied improv at The Second City in Chicago. In 1999
Sedaris, Dinello, Colbert and Rouse would also create the Comedy Central show "Strangers with Candy".
</item 9>

<item 10>
Arna Selznick
Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called
Dancingmonkeys with her husband/partner John van Bruggen.
</item 10>

<item 11>
The Dukes of Hazzard (film)
After retrieving the General Lee before Rosco can, the Dukes go to Atlanta to visit a local university geology lab, meeting up with Katie - Lynn Johnson (Nikki
Griffin), a Hazzard county girl and the Dukes' love interest, and her Australian roommate Annette (Jacqui Maxwell). At the lab, they discover Boss Hogg's
intentions of turning the county into a strip coalmine. They are later arrested by Atlanta Police after running from campus police. Back in Hazzard, Daisy
learns, with the help of Sheriff Deputy Enos Strate (Michael Weston), that Billy Prickett has been hired by Boss Hogg to participate in the Rally as a ringer.
Boss Hogg then heads to Atlanta where he informs the Duke boys, in lock - up, that they are too late to stop him and reveals that the vote on Hogg's proposition
is at the same time as the rally, explaining Billy Prickett's involvement. During a transfer from detainment, Daisy helps the boys escape from the patrol car
and they speed home to try to inform the townsfolk, escaping Atlanta Police, and the Georgia State Patrol after Bo out - maneuvers the city cops.
</item 11>

<item 12>
Alvarado Transportation Center
The Alvarado Transportation Center (ATC) is a multimodal transit hub located at 100 1st Street SW in Downtown Albuquerque, New Mexico. The complex was built as
a hub for Albuquerque's regional transit system and as a replacement for Albuquerque's previous bus depot and train station. The center serves ABQ RIDE, Amtrak,
Greyhound Lines, and the New Mexico Rail Runner Express commuter rail line.
</item 12>

<item 13>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 13>

<item 14>
Gilbert House (Worthington, Ohio)
The Gilbert House is a small historic residence in the city of Worthington, Ohio, United States. Constructed in the 1820s and later moved to the present
location, it has been named a historic site.
</item 14>

<item 15>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 15>

<item 16>
Toronto Coach Terminal
The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's
Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). The TTC managed the station
directly until July 8, 2012, when it was leased out in its entirety to bus lines Coach Canada and Greyhound Canada for $1.2 million annually. Opened in 1931 as
the Gray Coach Terminal, the Art Deco style terminal was home base for Gray Coach, an interurban bus service then owned by the TTC. It replaced an earlier open
air terminal, Gray Line Terminal.
</item 16>

<item 17>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 17>

<item 18>
Care Bears: Journey to Joke-a-lot
Care Bears: Journey to Joke-a-lot is a 2004 children's animated feature film, produced by Nelvana Limited and released by Lions Gate Home Entertainment.
Directed by Mike Fallows and written by Jeffrey Alan Schecter, this was the fourth film to star the Care Bears and their first in 17 years. This was also the
first one in the franchise to be computer-animated.
</item 18>

<item 19>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 19>

<item 20>
Hyundai Global 900
The Hyundai Global 900 (hangul:현대 글로벌900) is a heavy-duty bus built by Hyundai Motor Company. It was primarily available as short-body city bus and tourist
buses.
</item 20>
=== END ITEM id=4c67dcbb7d985a50 ===

=== ITEM id=62a9f9eb64fbd3cb ===
Gold sentences and facts:
Sentence 0: Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed Harris’s father had noticed that he resembled Pollock.
  Fact 0.0: Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner.
  Fact 0.1: Lee Krasner was Pollock's wife.
  Fact 0.2: Ed Harris received an Academy Award nomination for Best Actor for his portrayal of Pollock.
  Fact 0.3: The film was a long-term personal project for Harris.
  Fact 0.4: The film was based on Harris's previous reading of Pollock's biography.
  Fact 0.5: Ed Harris's father had noticed that Ed Harris resembled Pollock.
Sentence 1: The LeMat revolver was a. 42 or. 36 caliber cap & ball black powder revolver invented by Jean Alexandre LeMat of New Orleans, which featured an unusual secondary 20 gauge smooth - bore barrel capable of firing buckshot. It saw service with the armed forces of the Confederate States of America during the American Civil War of 1861 -- 65 and the Army of the Government of National Defense during the Franco - Prussian War.
  Fact 1.0: The LeMat revolver was a .42 or .36 caliber cap & ball black powder revolver.
  Fact 1.1: The LeMat revolver was invented by Jean Alexandre LeMat of New Orleans.
  Fact 1.2: The LeMat revolver featured an unusual secondary 20 gauge smooth-bore barrel capable of firing buckshot.
  Fact 1.3: The LeMat revolver saw service with the armed forces of the Confederate States of America during the American Civil War of 1861-65.
  Fact 1.4: The LeMat revolver saw service with the Army of the Government of National Defense during the Franco-Prussian War.

Retrieved items:
<item 1>
Wayne Dehart
Wayne Dehart is an American actor of film and television who has been onscreen since the 1980s. He has appeared in such films as "RoboCop 2", "A Perfect World"
and "Looper" and such television programs as "Walker, Texas Ranger", "Prison Break" and "Breaking Bad" (episode "Blood Money").
</item 1>

<item 2>
Walker, Texas Ranger
Name Portrayed by Occupation Seasons Pilot 5 6 7 8 Cordell Walker Chuck Norris Texas Ranger Main James Trivette Clarence Gilyard Texas Ranger Main Alexandra
Cahill Sheree J. Wilson Assistant District Attorney Main CD Parker Gailard Sartain former Texas Ranger, bar owner Main Noble Willingham Main Raymond Firewalker
Floyd Westerman, Apesanahkwat Walker's uncle Main Guest Trent Malloy Jimmy Wlcek karate instructor, private detective Recurring Main Carlos Sandoval Marco
Sanchez police detective Recurring Main Francis Gage Judson Mills Texas Ranger Main Sydney Cooke Nia Peeples Texas Ranger Main
</item 2>

<item 3>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 3>

<item 4>
Colt Walker
The 1847 Colt Walker was the largest and most powerful black powder repeating handgun ever made. It was created in the mid-1840s in a collaboration between
Texas Ranger Captain Samuel Hamilton Walker (1817 -- 47) and American firearms inventor Samuel Colt (1814 -- 62), building upon the earlier Colt Paterson
design. Walker wanted a handgun that was extremely powerful at close range.
</item 4>

<item 5>
Guy Williams (actor)
Guy Williams played Professor John Robinson, expert in astrophysics and geology, who commanded the mission of the Jupiter 2 spaceship, taking his family in a
voyage to colonize the Alpha Centauri star system.
</item 5>

<item 6>
The Master Gunfighter
The Master Gunfighter is a film released in 1975 in Panavision, written and produced by Tom Laughlin, who also played the lead as Finley. "The Master
Gunfighter" is mainly a remake of the 1969 Japanese film "Goyokin", although the story revolves around a true incident in the early 1800s involving massacred
Indians that occurred in the vicinity of Goleta, California.
</item 6>

<item 7>
Hank Schrader
Hank visits Saul's bodyguard Huell (Lavell Crawford) and manipulates him into believing that Walt has put a hit on him. Huell confesses that he and his partner
Kuby (Bill Burr) helped move Walt's money from a storage unit with a rental van, but that he does not know where Walt hid it. Hank then checks with the rental
company to learn that the van no longer has GPS. Hoping to learn the money's whereabouts, Hank and Jesse devise a plan to trick Walt. Jesse calls Walt claiming
that he has found the money and threatens to burn it if he does n't meet with him. Hank and Jesse follow Walt to the money's location via the cell phone signal.
Upon seeing that nobody is there, Walt realizes that Jesse has tricked him and calls his associate Jack Welker (Michael Bowen), telling him to bring his gang of
neo-Nazis to kill Jesse. He calls off the hit when he sees Hank and Gomez are accompanying Jesse. Walt gives himself up and lets Hank arrest him. When Jack's
crew arrive, a gunfight erupts in which Gomez is killed and Hank is wounded.
</item 7>

<item 8>
Shooter (TV series)
Shooter Promo art Genre Drama Action Thriller Based on Point of Impact by Stephen Hunter Developed by John Hlavin Starring Ryan Phillippe Shantel VanSanten
Cynthia Addai - Robinson Eddie McClintock Omar Epps Josh Stewart Gerald McRaney Composer (s) Bobby Krlic Country of origin United States Original language (s)
English No. of seasons No. of episodes 31 (list of episodes) Production Executive producer (s) Lorenzo di Bonaventura John Hlavin Stephen Levinson Mark Wahlberg
Producer (s) Ryan Phillippe Production location (s) Vancouver, British Columbia Santa Clarita, California Cinematography Michael Eley Jamie Reynoso Editor (s)
Gary D. Roach William Yeh Amy McGrath Zack Arnold Production company (s) Leverage Entertainment Closest to the Hole Productions Universal Cable Productions
Paramount Television Distributor NBCUniversal Television Distribution CBS Television Distribution Release Original network USA Network Original release November
15, 2016 (2016 - 11 - 15) -- September 13, 2018 (2018 - 09 - 13) External links Website
</item 8>

<item 9>
Gun Lords of Stirrup Basin
Gun Lords of Stirrup Basin is a 1937 American Western film directed by Sam Newfield for Supreme Pictures. It stars Bob Steele, Louis Stanley, and Karl Hackett.
</item 9>

<item 10>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 10>
=== END ITEM id=62a9f9eb64fbd3cb ===

=== ITEM id=a0c2cbdf4ebf458b ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 0.1: Papa Roach was formed in 1993.
  Fact 0.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix.
  Fact 0.3: The original lineup of Papa Roach consisted of guitarist Jerry Horton.
  Fact 0.4: The original lineup of Papa Roach consisted of drummer Dave Buckner.
  Fact 0.5: The original lineup of Papa Roach consisted of bassist Will James.
  Fact 0.6: The original lineup of Papa Roach consisted of trombonist Ben Luther.
Sentence 1: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 1.0: The city had a population of 1,307,402 according to the 2010 census.
  Fact 1.1: The city has a land area of 372.1 square miles (963.7 km2).
  Fact 1.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 1.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 1.4: The urban area of San Diego is the third-largest urban area in California.
  Fact 1.5: The urban area of San Diego ranks after the Los Angeles and San Francisco metropolitan areas in California by size.
  Fact 1.6: The Los Angeles and San Francisco metropolitan areas, along with the Riverside–San Bernardino area, form metropolitan areas in California larger than the San Diego metropolitan area.
  Fact 1.7: The San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 2: Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
  Fact 2.0: Veoh is an Internet television company based in San Diego, California.
  Fact 2.1: Veoh allows users to find and watch major studio content.
  Fact 2.2: Veoh allows users to find and watch independent productions.
  Fact 2.3: Veoh allows users to find and watch user-generated material.
  Fact 2.4: Veoh is a subsidiary of Israeli start-up Qlipso.
Sentence 3: Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to date.
  Fact 3.0: Infest is the second studio album of the American rock band Papa Roach.
  Fact 3.1: Infest is the major-label debut of the American rock band Papa Roach.
  Fact 3.2: Infest was released on April 25, 2000 through DreamWorks Records.
  Fact 3.3: Infest became the 20th highest-selling album of 2000 in the United States.
  Fact 3.4: The sound of Infest is nu metal and rap metal.
  Fact 3.5: Many of the songs on Infest contain rapping and hip hop influences.
  Fact 3.6: Infest was certified 3× Platinum in the U.S. on July 18, 2001.
  Fact 3.7: Infest peaked at 5 on the Billboard 200 chart.
  Fact 3.8: Infest earned the band a Grammy nomination for Best New Artist.
  Fact 3.9: Infest has sold more than seven million copies worldwide.
  Fact 3.10: Infest has sold three million copies in the U.S.
  Fact 3.11: Infest is Papa Roach's best-selling album to date.

Retrieved items:
<item 1>
Infest (album)
Infest is the second studio album and major-label debut by the American rock band Papa Roach. It was released on April 25, 2000 through DreamWorks Records, and
became the 20th highest-selling album of 2000 in the United States. The sound of the album is nu metal and rap metal. Many of the album songs contains rapping
and hip hop influences. It was certified 3× Platinum in the U.S. on July 18, 2001, and peaked at  5 on the "Billboard" 200 chart. This album earned the band a
Grammy nomination for Best New Artist. "Infest" has sold more than seven million copies worldwide with three million in U.S. and is their best-selling album to
date.
</item 1>

<item 2>
Oklahoma City
Oklahoma City is the principal city of the eight-county Oklahoma City Metropolitan Statistical Area in Central Oklahoma and is the state's largest urbanized
area. Based on population rank, the metropolitan area was the 42nd largest in the nation as of 2012.
</item 2>

<item 3>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 3>

<item 4>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 4>

<item 5>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 5>

<item 6>
New York City
Many Fortune 500 corporations are headquartered in New York City, as are a large number of foreign corporations. One out of ten private sector jobs in the city
is with a foreign company. New York City has been ranked first among cities across the globe in attracting capital, business, and tourists. This ability to
attract foreign investment helped New York City top the FDi Magazine American Cities of the Future ranking for 2013.
</item 6>

<item 7>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 7>

<item 8>
Veoh
Veoh is an Internet television company based in San Diego, California. It allows users to find and watch major studio content, independent productions and
user-generated material. The company is a subsidiary of Israeli start-up Qlipso.
</item 8>

<item 9>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 9>

<item 10>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 10>
=== END ITEM id=a0c2cbdf4ebf458b ===

=== ITEM id=f131dbad38f1bfb2 ===
Gold sentences and facts:
Sentence 0: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II, which quickly formed a temporary alliance with the Japanese in 1941, as the Japanese forces were already invading the peninsula of southern Thailand. The Phayap Army sent troops to invade and occupy northeastern Burma, which was former Thai territory that had been annexed by Britain much earlier. Also involved were the Japanese puppet states of Manchukuo and Mengjiang (consisting of most of Manchuria and parts of Inner Mongolia respectively), and the collaborationist Wang Jingwei regime (which controlled the coastal regions of China).
  Fact 0.0: The Axis states which assisted Japan included the authoritarian government of Thailand in World War II.
  Fact 0.1: The Thai government quickly formed a temporary alliance with the Japanese in 1941.
  Fact 0.2: The Japanese forces were already invading the peninsula of southern Thailand when the Thai government formed the alliance with them.
  Fact 0.3: The Phayap Army sent troops to invade and occupy northeastern Burma.
  Fact 0.4: Northeastern Burma was former Thai territory that had been annexed by Britain much earlier.
  Fact 0.5: The Japanese puppet states of Manchukuo and Mengjiang were also involved.
  Fact 0.6: Manchukuo consisted of most of Manchuria.
  Fact 0.7: Mengjiang consisted of parts of Inner Mongolia.
  Fact 0.8: The collaborationist Wang Jingwei regime was also involved.
  Fact 0.9: The Wang Jingwei regime controlled the coastal regions of China.
Sentence 1: Bang Bon (Thai: บางบอน, pronounced [bāːŋ bɔ̄ːn]) is one of the 50 districts (khet) of Bangkok, Thailand. Its neighbours, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok, Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province, and Nong Khaem District of Bangkok.
  Fact 1.0: Bang Bon (Thai: บางบอน) is one of the 50 districts (khet) of Bangkok, Thailand.
  Fact 1.1: Bang Bon is pronounced [bāːŋ bɔ̄ːn].
  Fact 1.2: The neighbours of Bang Bon, clockwise from north, are Bang Khae, Phasi Charoen, Chom Thong, and Bang Khun Thian districts of Bangkok.
  Fact 1.3: Mueang Samut Sakhon District and Krathum Baen District of Samut Sakhon Province are neighbours of Bang Bon.
  Fact 1.4: Nong Khaem District of Bangkok is a neighbour of Bang Bon.
Sentence 2: He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life, marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
  Fact 2.0: Manfredi made significant career progress through the court of King Vajiravudh.
  Fact 2.1: Manfredi left government office to work privately as the country was going through political change which abolished absolute monarchy.
  Fact 2.2: The political change also decreased government employment of foreigners.
  Fact 2.3: Manfredi adopted a Thai identity and way of life.
  Fact 2.4: Manfredi married a Thai woman and settled down permanently.
  Fact 2.5: Manfredi remained a relevant and respected figure in Thai architecture.
  Fact 2.6: Manfredi later became a lecturer at Chulalongkorn University.
  Fact 2.7: Manfredi's works include various royal residences and public institutions.
  Fact 2.8: Manfredi's works ranged in style from Venetian Gothic to modernist.
  Fact 2.9: Manfredi's works incorporated Thai traditional styles as well.
  Fact 2.10: Manfredi contributed to much of Bangkok's architectural heritage.
  Fact 2.11: No complete records of Manfredi's works were kept.

Retrieved items:
<item 1>
Le pillole di Ercole
When "Le pillole di Ercole" was first released in Italy in 1960 the Committee for the Theatrical Review of the Italian Ministry of Cultural Heritage and
Activities rated it as VM16: not suitable for children under 16. In addition, the committee imposed the modification of the following scenes: 1) the scene in
which Manfredi and Koscina hug each other on the bed will be shortened; 2) the scene in which Manfredi makes a house call to Valerie (reel 4); 3) the lines in
which De Sica says "...I know, when I am with a woman..." until "...a hay barn" must be deleted. Document N° 32710 signed on 3 September 1960 by Minister Renzo
Helfer.
</item 1>

<item 2>
Italian Eritrea
Benito Mussolini's rise to power in Italy in 1922 brought profound changes to the colonial government in Eritrea. After "il Duce" declared the birth of Italian
Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia in the new
Italian East Africa ("Africa Orientale Italiana") administrative territory. This Fascist period was characterized by imperial expansion in the name of a "new
Roman Empire".
</item 2>

<item 3>
Pacific War
In September 1940, Japan decided to cut China's only land line to the outside world by seizing Indochina, which was controlled at the time by Vichy France.
Japanese forces broke their agreement with the Vichy administration and fighting broke out, ending in a Japanese victory. On 27 September Japan signed a
military alliance with Germany and Italy, becoming one of the three Axis Powers. In practice, there was little coordination between Japan and Germany until
1944, by which time the U.S. was deciphering their secret diplomatic correspondence.
</item 3>

<item 4>
Military history of Italy during World War II
On 10 June 1940, as the French government fled to Bordeaux during the German invasion, declaring Paris an open city, Mussolini felt the conflict would soon end
and declared war on Britain and France. As he said to the Army's Chief - of - Staff, Marshal Badoglio:
</item 4>

<item 5>
Modern history
A series of international crises strained the League to its limits, the earliest being the invasion of Manchuria by Japan and the Abyssinian crisis of 1935/36
in which Italy invaded Abyssinia, one of the only free African nations at that time. The League tried to enforce economic sanctions upon Italy, but to no avail.
The incident highlighted French and British weakness, exemplified by their reluctance to alienate Italy and lose her as their ally. The limited actions taken by
the Western powers pushed Mussolini's Italy towards alliance with Hitler's Germany anyway. The Abyssinian war showed Hitler how weak the League was and
encouraged the remilitarization of the Rhineland in flagrant disregard of the Treaty of Versailles. This was the first in a series of provocative acts
culminating in the invasion of Poland in September 1939 and the beginning of the Second World War.
</item 5>

<item 6>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 6>

<item 7>
Events leading to the attack on Pearl Harbor
Beginning in 1938, the U.S. adopted a succession of increasingly restrictive trade restrictions with Japan. This included terminating its 1911 commercial treaty
with Japan in 1939, further tightened by the Export Control Act of 1940. These efforts failed to deter Japan from continuing its war in China, or from signing
the Tripartite Pact in 1940 with Nazi Germany and Fascist Italy, officially forming the Axis Powers.
</item 7>

<item 8>
Ercole Manfredi
He made significant career progress through the court of King Vajiravudh, but left government office to work privately as the country was going through
political change which abolished absolute monarchy and decreased government employment of foreigners. However, by adopting a Thai identity and way of life,
marrying a Thai woman and settling down permanently, Manfredi remained a relevant and respected figure in Thai architecture, and later became a lecturer at
Chulalongkorn University. His works include various royal residences and public institutions, ranging in style from Venetian Gothic to modernist, and
incorporated Thai traditional styles as well. He contributed to much of Bangkok's architectural heritage, but no complete records of his works were kept.
</item 8>

<item 9>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 9>

<item 10>
Eritrea
In 1922, Benito Mussolini's rise to power in Italy brought profound changes to the colonial government in Italian Eritrea. After il Duce declared the birth of
the Italian Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia
in the new Italian East Africa (Africa Orientale Italiana) administrative territory. This Fascist period was characterized by imperial expansion in the name of
a "new Roman Empire". Eritrea was chosen by the Italian government to be the industrial center of Italian East Africa.
</item 10>
=== END ITEM id=f131dbad38f1bfb2 ===

=== ITEM id=e3a8acbb7fed3b9d ===
Gold sentences and facts:
Sentence 0: Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been built over the creek. Its main tributary is East Branch Raven Creek.
  Fact 0.0: Raven Creek is a tributary of Fishing Creek.
  Fact 0.1: Raven Creek is in Columbia County, Pennsylvania, United States.
  Fact 0.2: Raven Creek flows through Sugarloaf Township, Benton Township, and Fishing Creek Township.
  Fact 0.3: The watershed of Raven Creek has an area.
  Fact 0.4: Numerous bridges, both covered and non-covered, have been built over Raven Creek.
  Fact 0.5: The main tributary of Raven Creek is East Branch Raven Creek.
Sentence 1: Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984 joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial rulings.
  Fact 1.0: Other states with long histories of no death penalty include Wisconsin, Rhode Island, Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont.
  Fact 1.1: Wisconsin is the only state with only one execution.
  Fact 1.2: Rhode Island had the death penalty reintroduced later, but it was unused and abolished again.
  Fact 1.3: The District of Columbia has abolished the death penalty.
  Fact 1.4: The District of Columbia last used the death penalty in 1957.
  Fact 1.5: Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum.
  Fact 1.6: Oregon reinstated the death penalty in a 1984 joint death penalty/life imprisonment referendum.
  Fact 1.7: The 1984 Oregon reinstatement referendum passed by an even higher margin than the 1964 abolition vote.
  Fact 1.8: A similar 1978 Oregon referendum succeeded but was not implemented due to judicial rulings.
Sentence 2: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 2.0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare.
  Fact 2.1: In its first year (1914), the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 2.2: Some members of the Prohibition Party were members of the Suffrage movement.
  Fact 2.3: The Socialist Party was similar to the Progressive Party in the county.
  Fact 2.4: The Socialist Party tried to make change from the outskirts of government.
  Fact 2.5: Socialism failed in its first year.
  Fact 2.6: Socialism still received attention from the press in its first year.
  Fact 2.7: The press was aware of the October Revolution (1918) in Russia, led by a similarly named government led by Vladimir Lenin.
  Fact 2.8: Russia is now the Soviet Union.

Retrieved items:
<item 1>
Capital punishment in the United States
Puerto Rico's constitution expressly forbids capital punishment, stating "The death penalty shall not exist", setting it apart from all U.S. states and
territories other than Michigan, which also has a constitutional prohibition (eleven other states and the District of Columbia have abolished capital punishment
through statutory law). However, capital punishment is still applicable to offenses committed in Puerto Rico, if they fall under the jurisdiction of the federal
government, though federal death penalty prosecutions there have generated significant controversy.
</item 1>

<item 2>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 2>

<item 3>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 3>

<item 4>
Capital punishment in the United States
Previous post-Furman mass clemencies took place in 1986 in New Mexico, when Governor Toney Anaya commuted all death sentences because of his personal opposition
to the death penalty. In 1991, outgoing Ohio Governor Dick Celeste commuted the sentences of eight prisoners, among them all four women on the state's death
row. And during his two terms (1979–1987) as Florida's Governor, Bob Graham, although a strong death penalty supporter who had overseen the first post-Furman
involuntary execution as well as 15 others, agreed to commute the sentences of six people on the grounds of "possible innocence" or "disproportionality."
</item 4>

<item 5>
Capital punishment in the United States
The method of execution of federal prisoners for offenses under the Violent Crime Control and Law Enforcement Act of 1994 is that of the state in which the
conviction took place. If the state has no death penalty, the judge must choose a state with the death penalty for carrying out the execution. For offenses
under the Drug Kingpin Act of 1988, the method of execution is lethal injection. The Federal Correctional Complex in Terre Haute, Indiana is currently the home
of the only death chamber for federal death penalty recipients in the United States, where inmates are put to death by lethal injection. The complex has so far
been the only location used for federal executions post-Gregg. Timothy McVeigh and Juan Garza were put to death in June 2001, and Louis Jones, Jr. was put to
death on March 18, 2003.
</item 5>

<item 6>
Capital punishment in the United States
Several states have never had capital punishment, the first being Michigan, which abolished it shortly after entering the Union. (However, the United States
government executed Tony Chebatoris at the Federal Correctional Institution in Milan, Michigan in 1938.) Article 4, Section 46 of Michigan's fourth Constitution
(ratified in 1963; effective in 1964) prohibits any law providing for the penalty of death. Attempts to change the provision have failed. In 2004, a
constitutional amendment proposed to allow capital punishment in some circumstances failed to make it on the November ballot after a resolution failed in the
legislature and a public initiative failed to gather enough signatures.
</item 6>

<item 7>
Capital punishment in the United States
Congress acted defiantly toward the Supreme Court by passing the Drug Kingpin Act of 1988 and the Federal Death Penalty Act of 1994 that made roughly fifty
crimes punishable by death, including crimes that do not always involve the death of someone. Such non-death capital offenses include treason, espionage (spying
for another country), and high-level drug trafficking. Since no one has yet been sentenced to death for such non-death capital offenses, the Supreme Court has
not ruled on their constitutionality.
</item 7>

<item 8>
Furman v. Georgia
In the following four years, 37 states enacted new death penalty laws aimed at overcoming the court's concerns about arbitrary imposition of the death penalty.
Several statutes that mandated bifurcated trials, with separate guilt - innocence and sentencing phases, and imposing standards to guide the discretion of
juries and judges in imposing capital sentences, were upheld in a series of Supreme Court decisions in 1976, led by Gregg v. Georgia. Other statutes enacted in
response to Furman, such as Louisiana's which mandated imposition of the death penalty upon conviction of a certain crime, were struck down in cases of that
same year.
</item 8>

<item 9>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 9>

<item 10>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 10>
=== END ITEM id=e3a8acbb7fed3b9d ===

=== ITEM id=934dee08ba32f319 ===
Gold sentences and facts:
Sentence 0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo), Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
  Fact 0.0: Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6).
  Fact 0.1: Antonio Vivaldi composed two concertos for two mandolins and orchestra.
  Fact 0.2: Wolfgang Amadeus Mozart placed the mandolin in his 1787 work Don Giovanni.
  Fact 0.3: Beethoven created four variations of the mandolin.
  Fact 0.4: Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il giovane in 1707.
  Fact 0.5: George Frideric Handel composed Alexander Balus in 1748.
  Fact 0.6: Giovani Battista Gervasio composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.7: Giuseppe Giuliano composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.8: Emanuele Barbella composed a Sonata in D major for Mandolin and Basso Continuo.
  Fact 0.9: Domenico Scarlatti composed Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo.
  Fact 0.10: Addiego Guerra composed a Sonata in G major for Mandolin and Basso Continuo.
Sentence 1: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 1.0: The Rialto Bridge is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 1.1: The Rialto Bridge is called Ponte di Rialto in Italian and Ponte de Rialto in Venetian.
  Fact 1.2: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 1.3: The Rialto Bridge has been rebuilt several times since its first construction as a pontoon bridge in the 12th century.
  Fact 1.4: The Rialto Bridge is now a significant tourist attraction in the city of Venice.
Sentence 2: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 2.0: Orlando furioso RV 819 is a three-act opera.
  Fact 2.1: Orlando furioso RV 819 was staged at the Teatro San Angelo, Venice, in 1714.
  Fact 2.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 2.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 2.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 2.5: Giovanni Alberto Ristori's 'Orlando furioso' was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 2.6: The music of Giovanni Alberto Ristori's 'Orlando furioso' survives in a few fragments retained in the score of RV 819.
  Fact 2.7: Vivaldi's first cataloguer, Peter Ryom, did not assign the opera a RV number.
  Fact 2.8: Peter Ryom catalogued the opera as RV Anh. 84.
  Fact 2.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.

Retrieved items:
<item 1>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 1>

<item 2>
Pezzo capriccioso
Pyotr Ilyich Tchaikovsky composed his Pezzo capriccioso, Op. 62, for cello and orchestra in a single week in August 1887. Belying its title, this work is
written in the somber key of B minor, the same key as the Symphony No. 6 "Pathétique". The "Pezzo" is not capricious in a lighthearted sense. The "capriccioso"
aspect comes from Tchaikovsky's fanciful treatment of various aspects of the work's simple theme. Despite some rapid passages and a turn to the major key,
Tchaikovsky preserves the basic pulse and sober mood throughout the piece.
</item 2>

<item 3>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 3>

<item 4>
Mass in G major, K. 49
Mozart wrote the Mass in G major at the age of 12. It was however neither his first setting of a part of the mass ordinary — two years earlier he had already
composed a Kyrie (K. 33) —, nor was it his largest composition with a religious theme up to date: his sacred musical play "Die Schuldigkeit des ersten Gebots"
had been premiered in the previous year.
</item 4>

<item 5>
Frédéric Chopin
In September 1828 Chopin, while still a student, visited Berlin with a family friend, zoologist Feliks Jarocki, enjoying operas directed by Gaspare Spontini and
attending concerts by Carl Friedrich Zelter, Felix Mendelssohn and other celebrities. On an 1829 return trip to Berlin, he was a guest of Prince Antoni
Radziwiłł, governor of the Grand Duchy of Posen—himself an accomplished composer and aspiring cellist. For the prince and his pianist daughter Wanda, he
composed his Introduction and Polonaise brillante in C major for cello and piano, Op. 3.
</item 5>

<item 6>
Clarinet Concerto No. 2 (Weber)
Carl Maria von Weber wrote his Clarinet Concerto No. 2 in E major, Op. 74, J. 118 in 1811, and premiered on December 25, 1813. It is composed of three
movements:
</item 6>

<item 7>
Violin Concerto (Nielsen)
Carl Nielsen's Concerto for Violin and orchestra, op. 33 [D.F.61] was written for Hungarian violinist Dr. Emil Telmányi, Nielsen's son-in-law, in 1911. The
concerto has three movements , including a slow prelude.
</item 7>

<item 8>
Overture in the French style, BWV 831
The Overture in the French style, BWV 831, original title Ouvertüre nach Französischer Art, also known as the French Overture and published as the second half
of Clavier-Übung II in 1735 (paired with the "Italian Concerto"), is a suite in B minor for two-manual harpsichord written by Johann Sebastian Bach. An earlier
version of this work exists, in the key of C minor (BWV 831a); the work was transposed into B minor to complete the cycle of tonalities in Parts One and Two of
the Clavier-Übung. The keys of the six Partitas (B major, C minor, A minor, D major, G major, E minor) form a sequence of intervals going up and then down by
increasing amounts: a second up (B to C), a third down (C to A), a fourth up (A to D), a fifth down (D to G), and finally a sixth up (G to E).
</item 8>

<item 9>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 9>

<item 10>
Cello Concerto No. 2 (Haydn)
Joseph Haydn's Concerto No. 2 in D Major for cello and orchestra, Hob. VIIb/2, Op. 101, was composed in 1783 for Antonín Kraft, a cellist of Prince Nikolaus's
Esterházy Orchestra.
</item 10>

<item 11>
Paris
Romantic-era composers (in Paris) include Hector Berlioz (La Symphonie fantastique), Charles Gounod (Faust), Camille Saint-Saëns (Samson et Delilah), Léo
Delibes (Lakmé) and Jules Massenet (Thaïs), among others. Georges Bizet's Carmen premiered 3 March 1875. Carmen has since become one of the most popular and
frequently-performed operas in the classical canon; Impressionist composers Claude Debussy ((La Mer) and Maurice Ravel (Boléro) also made significant
contributions to piano (Clair de lune, Miroirs), orchestra, opera (Palléas et Mélisande), and other musical forms. Foreign-born composers have made their homes
in Paris and have made significant contributions both with their works and their influence. They include Frédéric Chopin (Poland), Franz Liszt (Hungary),
Jacques Offenbach (Germany), and Igor Stravinsky (Russia).
</item 11>

<item 12>
Frédéric Chopin
The two mature piano sonatas (No. 2, Op. 35, written in 1839 and No. 3, Op. 58, written in 1844) are in four movements. In Op. 35, Chopin was able to combine
within a formal large musical structure many elements of his virtuosic piano technique—"a kind of dialogue between the public pianism of the brilliant style and
the German sonata principle". The last movement, a brief (75-bar) perpetuum mobile in which the hands play in unmodified octave unison throughout, was found
shocking and unmusical by contemporaries, including Schumann. The Op. 58 sonata is closer to the German tradition, including many passages of complex
counterpoint, "worthy of Brahms" according to the music historians Kornel Michałowski and Jim Samson.
</item 12>

<item 13>
Chromatic Fantasia and Fugue
The Chromatic Fantasia and Fugue in D minor, , is a work for harpsichord by Johann Sebastian Bach. Bach probably composed it during his time in Köthen from 1717
to 1723. The piece was already regarded as a unique masterpiece during his lifetime. It is now often played on piano.
</item 13>

<item 14>
Antonio Vivaldi
Antonio Lucio Vivaldi (Italian: (anˈtɔːnjo ˈluːtʃo viˈvaldi); 4 March 1678 -- 28 July 1741) was an Italian Baroque musical composer, virtuoso violinist,
teacher, and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across
Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best - known work is a series of violin concertos known as the Four Seasons.
</item 14>

<item 15>
Piano Sonata in A minor, D 784 (Schubert)
Franz Schubert's Piano Sonata in A minor, D 784 (posthumously published as Op. 143), is one of Schubert's major compositions for the piano. Schubert composed
the work in February 1823, perhaps as a response to his illness the year before. It was however not published until 1839, eleven years after his death. It was
given the opus number 143 and a dedication to Felix Mendelssohn by its publishers. The D 784 sonata, Schubert's last to be in three movements, is seen by many
to herald a new era in Schubert's output for the piano, and to be a profound and sometimes almost obsessively tragic work.
</item 15>

<item 16>
Flute sonata in E minor (HWV 379)
The Flute sonata in E minor (HWV 379) was composed (circa 1727-28) by George Frideric Handel for flute and keyboard (harpsichord). The work is also referred to
as "Opus 1 No. 1a", and was first published in 1879 by Chrysander. Other catalogues of Handel's music have referred to the work as HG xxvii,2; and HHA iv/3,2.
</item 16>

<item 17>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 17>

<item 18>
Classical music
Classical music has often incorporated elements or material from popular music of the composer's time. Examples include occasional music such as Brahms' use of
student drinking songs in his Academic Festival Overture, genres exemplified by Kurt Weill's The Threepenny Opera, and the influence of jazz on early- and
mid-20th-century composers including Maurice Ravel, exemplified by the movement entitled "Blues" in his sonata for violin and piano. Certain postmodern,
minimalist and postminimalist classical composers acknowledge a debt to popular music.
</item 18>

<item 19>
Violin Concerto (Mendelssohn)
Felix Mendelssohn's Violin Concerto in E minor, Op. 64, is his last large orchestral work. It forms an important part of the violin repertoire and is one of the
most popular and most frequently performed violin concertos in history. A typical performance lasts just under half an hour.
</item 19>

<item 20>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 20>
=== END ITEM id=934dee08ba32f319 ===

=== ITEM id=9a793401d9bf81c0 ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 0.1: The Indonesia–Timor Leste Commission on Truth and Friendship was established jointly by the governments of Indonesia and East Timor.
  Fact 0.2: The Indonesia–Timor Leste Commission on Truth and Friendship was established in August 2005.
  Fact 0.3: The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999.
  Fact 0.4: The commission sought to find the 'conclusive truth' behind the events.
  Fact 0.5: The commission held private hearings and document reviews.
  Fact 0.6: The commission handed in its final report on July 15, 2008.
  Fact 0.7: The commission handed its final report to the presidents of both nations.
  Fact 0.8: The final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.9: The report provided the first acknowledgement by the government of Indonesia of human rights violations committed by state institutions in Timor.
  Fact 0.10: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 1.0: The Democratic Republic of Timor-Leste has the Tetum name Repúblika Demokrátika Timór Lorosa'e.
  Fact 1.1: The Democratic Republic of Timor-Leste has the Portuguese name República Democrática de Timor-Leste.
  Fact 1.2: The motto of Timor-Leste is 'Unidade, Acção, Progresso' in Portuguese.
  Fact 1.3: The motto of Timor-Leste is 'Unidade, Asaun, Progresu' in Tetum.
  Fact 1.4: The motto means 'Unity, Action, Progress' in English.
  Fact 1.5: The anthem of Timor-Leste is 'Pátria', meaning 'Fatherland' in English.
  Fact 1.6: The capital and largest city of Timor-Leste is Dili.
  Fact 1.7: Dili is located at coordinates 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 1.8: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 1.9: The national languages of Timor-Leste include Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 1.10: In 2010, 96.9% of the religious population of Timor-Leste was Roman Catholic.
  Fact 1.11: In 2010, 3.1% of the religious population of Timor-Leste followed other religions.
  Fact 1.12: The demonym for people of Timor-Leste is East Timorese or Timorese.
  Fact 1.13: Maubere is an informal demonym for people of Timor-Leste.
  Fact 1.14: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 1.15: The president of Timor-Leste is Francisco Guterres.
  Fact 1.16: The prime minister of Timor-Leste is Mari Alkatiri.
  Fact 1.17: The legislature of Timor-Leste is the National Parliament.
  Fact 1.18: Timor-Leste was formed from Portuguese Timor, which dates to the 16th century.
  Fact 1.19: Timor-Leste declared independence on 28 November 1975.
  Fact 1.20: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 1.21: Timor-Leste was administered by UNTAET from 25 October 1999.
  Fact 1.22: Timor-Leste restored its independence on 20 May 2002.
  Fact 1.23: The total area of Timor-Leste is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 1.24: Timor-Leste has negligible water area.
  Fact 1.25: The 2015 census population of Timor-Leste was 1,167,242.
  Fact 1.26: The population density of Timor-Leste is 78 per km² (202.0 per sq mi).
  Fact 1.27: The 2017 estimated total GDP (PPP) of Timor-Leste is $4.567 billion.
  Fact 1.28: The 2017 estimated per capita GDP (PPP) of Timor-Leste is $5,479, ranked 148th.
  Fact 1.29: The 2014 estimated total nominal GDP of Timor-Leste is $2.498 billion.
  Fact 1.30: The 2014 estimated per capita nominal GDP of Timor-Leste is $3,330.
  Fact 1.31: The HDI of Timor-Leste in 2015 was 0.605, medium, ranked 133rd.
  Fact 1.32: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 1.33: Timor-Leste is in the UTC + 9 time zone.
  Fact 1.34: Timor-Leste drives on the left.
  Fact 1.35: The calling code of Timor-Leste is +670.
  Fact 1.36: The ISO 3166 code of Timor-Leste is TL.
  Fact 1.37: The internet top-level domain of Timor-Leste is .tl.
  Fact 1.38: The website of Timor-Leste is timor-leste.gov.tl.
  Fact 1.39: Fifteen further national languages are recognised by the Constitution of Timor-Leste.
  Fact 1.40: Centavo coins are also used in Timor-Leste.
  Fact 1.41: The code 'tp' has been phased out.
Sentence 2: Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
  Fact 2.0: Ambelau or Ambalau is a volcanic island in the Banda Sea.
  Fact 2.1: Ambelau is within the Maluku Islands of Indonesia.
  Fact 2.2: The island forms an administrative district.
  Fact 2.3: The Ambelau administrative district is part of South Buru Regency.
  Fact 2.4: The Ambelau administrative district is part of Maluku province, Indonesia.
  Fact 2.5: Ambelau has a land area of 201.7 km².
  Fact 2.6: Ambelau had a population of 6,846 at the 2010 Census.
  Fact 2.7: The administrative center of Ambelau is Wailua.
  Fact 2.8: Wailua is a settlement located at the south of the island.
  Fact 2.9: About half of the island's population is indigenous Ambelau people who speak Ambelau language.
  Fact 2.10: The other half of the island's population are mostly immigrants from the nearby Maluku Islands and Java.

Retrieved items:
<item 1>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 1>

<item 2>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 2>

<item 3>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 3>

<item 4>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 4>

<item 5>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 5>

<item 6>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 6>

<item 7>
Ambelau
Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the
South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative
center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak
Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
</item 7>

<item 8>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 8>

<item 9>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 9>

<item 10>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 10>
=== END ITEM id=9a793401d9bf81c0 ===
