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

=== ITEM id=799822d90762dd0e ===
Gold sentences and facts:
Sentence 0: Ten High is a brand of American whiskey first introduced in the 1930s by Hiram Walker & Sons, now produced by the Barton Brands division of the Sazerac Company. The name "Ten High" refers to a barrel storage location at least ten ricks high, as barrels in the upper part of the aging warehouse mature faster. Although the brand name evoked this storage method, the manufacturer did not actually promise that the brand was from barrels aged in such locations.
  Fact 0.0: Ten High is a brand of American whiskey.
  Fact 0.1: Ten High was first introduced in the 1930s.
  Fact 0.2: Ten High was first introduced by Hiram Walker & Sons.
  Fact 0.3: Ten High is now produced by the Barton Brands division of the Sazerac Company.
  Fact 0.4: The name Ten High refers to a barrel storage location at least ten ricks high.
  Fact 0.5: Barrels in the upper part of the aging warehouse mature faster.
  Fact 0.6: The brand name Ten High evoked the barrel storage method.
  Fact 0.7: The manufacturer did not actually promise that the Ten High brand was from barrels aged in such locations.
Sentence 1: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 1.0: Brazilians of at least partial African heritage make up a large percentage of the population of Brazil.
  Fact 1.1: Few blacks in Brazil have been elected as politicians.
  Fact 1.2: The city of Salvador, Bahia is 80% people of color.
  Fact 1.3: Voters in Salvador, Bahia have not elected a mayor of color.
  Fact 1.4: Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement.
  Fact 1.5: The Voting Rights Act of 1965 protected the franchise for minorities.
  Fact 1.6: Blacks in the South regained the power to vote for the first time since the turn of the 20th century.
  Fact 1.7: New Orleans elected its first black mayor in the 1970s.
  Fact 1.8: New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
Sentence 2: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 2.0: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail.
  Fact 2.1: The Sazerac is named for the Sazerac de Forge et Fils brand of cognac brandy.
  Fact 2.2: The Sazerac de Forge et Fils cognac brandy served as the Sazerac's original main ingredient.
  Fact 2.3: The Sazerac drink is most traditionally a combination of (the sentence ends here).

Retrieved items:
<item 1>
2016 London mayoral election
This was the first election to not feature either of the two previous holders of the office, Ken Livingstone and Boris Johnson, who had run against each other
in 2008 and 2012. Johnson, as incumbent mayor, had chosen not to stand for re-election for a third term in office, having been elected as the Conservative Party
MP for Uxbridge and South Ruislip at the 2015 general election. The campaign was dominated by the personal battle between Goldsmith and Khan, and their
contrasting class and ethnic backgrounds. Through his victory, Khan became the second Labour Party Mayor of London after Livingstone, and the first Muslim mayor
of a European Union capital city.
</item 1>

<item 2>
Detroit
Over a 60-year period, white flight occurred in the city. According to an estimate of the Michigan Metropolitan Information Center, from 2008 to 2009 the
percentage of non-Hispanic White residents increased from 8.4% to 13.3%. Some empty nesters and many younger White people moved into the city while many African
Americans moved to the suburbs.
</item 2>

<item 3>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 3>

<item 4>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 4>

<item 5>
Detroit
Beginning with its incorporation in 1802, Detroit has had a total of 74 mayors. Detroit's last mayor from the Republican Party was Louis Miriani, who served
from 1957 to 1962. In 1973, the city elected its first black mayor, Coleman Young. Despite development efforts, his combative style during his five terms in
office was not well received by many suburban residents. Mayor Dennis Archer, a former Michigan Supreme Court Justice, refocused the city's attention on
redevelopment with a plan to permit three casinos downtown. By 2008, three major casino resort hotels established operations in the city.
</item 5>

<item 6>
E. Denise Simmons
E. Denise Simmons is the former mayor of Cambridge, Massachusetts, having served her first mayoral term during the 2008–2009 term and she was the first openly
lesbian African-American mayor in the United States. The previous mayor of Cambridge, Kenneth Reeves, was the first openly gay African-American mayor in the
United States. As Cambridge mayor, Simmons served as head of the city's legislative body—while the non-elected city manager serves as the city's chief executive
officer.
</item 6>

<item 7>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 7>

<item 8>
Mayor of Jersey City, New Jersey
The Mayor of the City of Jersey City is the head of the executive branch of government of Jersey City, New Jersey, United States. The mayor has the duty to
enforce the municipal charter and ordinances; prepare the annual budget; appoint deputy mayors, department heads, and aides; and approve or veto ordinances
passed by the City Council. The mayor is popularly elected in a nonpartisan general election. The office is held for a four - year term without term limits,
although the current term is a four - and - a-half - year term, due to a change in election dates.
</item 8>

<item 9>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 9>

<item 10>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 10>

<item 11>
Vangjush Dako
Vangjush Dako is the current mayor of the city of Durrës, Albania. He was elected to the post following the February 2007 local elections. He is a member of the
Socialist Party of Albania.
</item 11>

<item 12>
James Hannell
James Hannell (1 December 1813 – 31 December 1876) was an auctioneer, publican, and Australian politician elected as a member of the New South Wales Legislative
Assembly, the first Mayor of Newcastle, and the first Mayor of Wickham.
</item 12>

<item 13>
2013 Dunedin mayoral election
The 2013 Dunedin mayoral election was held on Saturday, 12 October 2013 and was conducted under the single transferable voting system. Dave Cull, Dunedin's 57th
mayor, was re-elected after seeing off eight challengers.
</item 13>

<item 14>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 14>

<item 15>
Richmond, Virginia
Richmond city government consists of a city council with representatives from nine districts serving in a legislative and oversight capacity, as well as a
popularly elected, at-large mayor serving as head of the executive branch. Citizens in each of the nine districts elect one council representative each to serve
a four-year term. Beginning with the November 2008 election Council terms was lengthened to 4 years. The city council elects from among its members one member
to serve as Council President and one to serve as Council Vice President. The city council meets at City Hall, located at 900 E. Broad St., 2nd Floor, on the
second and fourth Mondays of every month, except August.
</item 15>

<item 16>
2017 New York City mayoral election
An election for Mayor of New York City was held on November 7, 2017. Bill de Blasio, the incumbent mayor, won re-election to a second term.
</item 16>

<item 17>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 17>

<item 18>
Raeanne Presley
Raeanne Presley is an American politician of the Republican Party, having served four terms as Mayor of Branson, Missouri. Presley had previously served as an
alderman in Branson, and had lost an election for mayor to Lou Schaeffer in the mid-1990s. She was defeated for re-election in 2015 by the current mayor, Karen
Best.
</item 18>

<item 19>
2017 Raleigh mayoral election
The biennial nonpartisan election for the Mayor of Raleigh, North Carolina was held on Tuesday, Oct. 10, 2017. As no candidate won a majority of the vote in the
first round, a runoff was held on November 7, 2017, as requested by the second - place finisher, Charles Francis. Incumbent Mayor Nancy McFarlane defeated
Francis in the runoff, winning a fourth term in office.
</item 19>

<item 20>
Auckland
In October 2010, Manukau City mayor Len Brown was elected mayor of the amalgamated Auckland Council. He was re-elected for a second term in October 2013. Brown
did not stand for re-election in the 2016 mayoral election, and was succeeded by successful candidate Phil Goff in October 2016. Twenty councillors make up the
remainder of the Auckland Council governing body, elected from thirteen electoral wards.
</item 20>

<item 21>
Michael F. Flaherty
Michael F. Flaherty (born 1969) is an at-large member of the Boston City Council. Flaherty is a member of the United States Democratic Party. He was elected
Boston City Council Vice President in 2001 and Boston City Council President from 2002 to 2006.
</item 21>

<item 22>
Charlotte Golar Richie
Charlotte Golar Richie (born December 11, 1958 in Brooklyn) serves as the senior vice president for public policy, advocacy and government relations for
YouthBuild USA. She was a candidate for the mayor of Boston in the 2013 election. As of 2014, she is one of the three Commissioners of the Massachusetts
Commission Against Discrimination.
</item 22>

<item 23>
Detroit
While Blacks/African-Americans comprised only 13 percent of Michigan's population in 2010, they made up nearly 82 percent of Detroit's population. The next
largest population groups were Whites, at 10 percent, and Hispanics, at 6 percent. According to the 2010 Census, segregation in Detroit has decreased in
absolute and in relative terms. In the first decade of the 21st century, about two-thirds of the total black population in metropolitan area resided within the
city limits of Detroit. The number of integrated neighborhoods has increased from 100 in 2000 to 204 in 2010. The city has also moved down the ranking, from
number one most segregated to number four. A 2011 op-ed in The New York Times attributed the decreased segregation rating to the overall exodus from the city,
cautioning that these areas may soon become more segregated. This pattern already happened in the 1970s, when apparent integration was actually a precursor to
white flight and resegregation. Over a 60-year period, white flight occurred in the city.
</item 23>

<item 24>
Freemasonry
Widespread segregation in 19th- and early 20th-century North America made it difficult for African-Americans to join Lodges outside of Prince Hall jurisdictions
– and impossible for inter-jurisdiction recognition between the parallel U.S. Masonic authorities. By the 1980s, such discrimination was a thing of the past,
and today most U.S. Grand Lodges recognise their Prince Hall counterparts, and the authorities of both traditions are working towards full recognition. The
United Grand Lodge of England has no problem with recognising Prince Hall Grand Lodges. While celebrating their heritage as lodges of black Americans, Prince
Hall is open to all men regardless of race or religion.
</item 24>

<item 25>
Frank Kubatzki
Frank Kubatzki (May 12, 1877 – ?) was an American blacksmith from Milwaukee who served three terms as a Democratic member of the Wisconsin State Assembly
representing the 8th Milwaukee County District (8th Ward of the City of Milwaukee).
</item 25>

<item 26>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 26>

<item 27>
New York City
The city's population in 2010 was 44% white (33.3% non-Hispanic white), 25.5% black (23% non-Hispanic black), 0.7% Native American, and 12.7% Asian. Hispanics
of any race represented 28.6% of the population, while Asians constituted the fastest-growing segment of the city's population between 2000 and 2010; the
non-Hispanic white population declined 3 percent, the smallest recorded decline in decades; and for the first time since the Civil War, the number of blacks
declined over a decade.
</item 27>

<item 28>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 28>

<item 29>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 29>

<item 30>
Black people
Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of
Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black
majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected
the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its
first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
</item 30>

<item 31>
Ten High
Ten High is a brand of American whiskey first introduced in the 1930s by Hiram Walker & Sons, now produced by the Barton Brands division of the Sazerac Company.
The name "Ten High" refers to a barrel storage location at least ten ricks high, as barrels in the upper part of the aging warehouse mature faster. Although the
brand name evoked this storage method, the manufacturer did not actually promise that the brand was from barrels aged in such locations.
</item 31>

<item 32>
Market Square (High Point, North Carolina)
Market Square is a furniture showroom complex in High Point, North Carolina, owned by International Market Centers which is the largest building in North
Carolina on the National Register of Historic Places (NRHP), and the sixth largest in the United States. Known also as Tomlinson Chair Manufacturing Company
Complex, it was listed on the NRHP under that name. The former manufacturing complex includes the oldest factory building in the city, and its renovation has
been credited with making High Point a successful furniture exhibition center. A 16-story addition in 1990 is one of the city's tallest buildings.
</item 32>

<item 33>
African Meeting House
The façade of the African Meeting House is an adaptation of a design for a townhouse published by Boston architect Asher Benjamin. In addition to its religious
and educational activities, the meeting house became a place for celebrations and political and anti-slavery meetings. The African Meeting House was remodeled
by the congregation in the 1850s.
</item 33>

<item 34>
Dunbar Hospital
The Dunbar Hospital was the first hospital for the black community in Detroit, Michigan. It is located at 580 Frederick Street, and is currently the
administrative headquarters of the Detroit Medical Society. It was listed on the National Register of Historic Places in 1979.
</item 34>

<item 35>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 35>

<item 36>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 36>

<item 37>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 37>

<item 38>
2017 Atlantic City mayoral election
The 2017 Atlantic City mayoral election was held on November 7, 2017 to elect the Mayor of Atlantic City, New Jersey. Primary elections were held on June 6.
Incumbent Republican Don Guardian lost re-election to a second term to Democratic city councilman Frank Gilliam.
</item 38>

<item 39>
Lodewijk Asscher
Asscher worked as a researcher at the University of Amsterdam from 1996 until 2002. He was elected as a Municipal councillor of Amsterdam on 8 March 2002, he
became the Parliamentary leader of the Labour Party in the Municipal council on 3 April 2004. He worked as a associate professor of Intellectual property law at
the University of Amsterdam from 1 May 2002 until 1 May 2006. Asscher was the Lijsttrekker (top candidate) for the Labour Party in the 2006 municipal election
and became Deputy Mayor and Alderman on 26 April 2006. Following the resignation of Mayor of Amsterdam Job Cohen to run for the Labour Party leadership for the
election of 2010, Asscher as Deputy Mayor served as acting Mayor of Amsterdam from 12 March 2010 until 7 July 2010. After the election of 2012 Asscher was
appointed as Deputy Prime Minister and Minister of Social Affairs and Employment in the Cabinet Rutte II, serving from 5 November 2012 until 26 October 2017.
</item 39>

<item 40>
List of mayors of Willoughby
This is a list of the Mayors of Willoughby City Council and its predecessors, a local government area of New South Wales, Australia. The official title of
Mayors while holding office is: His/Her Worship The Mayor of Willoughby. First incorporated on 23 October 1865 as the Municipality of Willoughby, the council
first met to elect six Aldermen and two Auditors on 16 December 1865, in the house of James Harris French and the first Chairman, James William Bligh, was
elected on 1 January 1866. With the enactment of the "Municipalities Act, 1867" the title of Chairman was changed to "Mayor".
</item 40>

<item 41>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 41>

<item 42>
Hayneville, Alabama
Hayneville is a town in Lowndes County, Alabama, United States. At the 2010 census the population was 932, down from its record high of 1,177 in 2000. The city
is the county seat of Lowndes County. It is also part of the Montgomery Metropolitan Statistical Area. It initially incorporated in 1831, but lapsed, finally
reincorporating in 1967. Before 1970, the town appeared only twice on the U.S. Census: in 1850 and 1890. The 1850 estimate of 800 residents ranked it as the
largest town in the county at the time.
</item 42>

<item 43>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 43>

<item 44>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 44>

<item 45>
Miami
The government of the City of Miami (proper) uses the mayor-commissioner type of system. The city commission consists of five commissioners which are elected
from single member districts. The city commission constitutes the governing body with powers to pass ordinances, adopt regulations, and exercise all powers
conferred upon the city in the city charter. The mayor is elected at large and appoints a city manager. The City of Miami is governed by Mayor Tomás Regalado
and 5 City commissioners which oversee the five districts in the City. The commission's regular meetings are held at Miami City Hall, which is located at 3500
Pan American Drive on Dinner Key in the neighborhood of Coconut Grove .
</item 45>

<item 46>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 46>

<item 47>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 47>

<item 48>
Black people
By that time, the majority of black people in the United States were native-born, so the use of the term "African" became problematic. Though initially a source
of pride, many blacks feared that the use of African as an identity would be a hindrance to their fight for full citizenship in the US. They also felt that it
would give ammunition to those who were advocating repatriating black people back to Africa. In 1835, black leaders called upon Black Americans to remove the
title of "African" from their institutions and replace it with "Negro" or "Colored American". A few institutions chose to keep their historic names, such as the
African Methodist Episcopal Church. African Americans popularly used the terms "Negro" or "colored" for themselves until the late 1960s.
</item 48>

<item 49>
Houston
The racial makeup of the city was 49.3% White, 25.3% African American, 5.3% Asian, 0.7% American Indian, 0.1% Pacific Islander, 16.5% from some other race, and
3.1% from two or more races. In addition, Hispanics made up 37.4% of Houston's population while non-Hispanic whites made up 30.8%, down from 62.4% in 1970.
</item 49>

<item 50>
Houston
According to the 2010 Census, whites made up 51% of Houston's population; 26% of the total population were non-Hispanic whites. Blacks or African Americans made
up 25% of Houston's population. American Indians made up 0.7% of the population. Asians made up 6% (1.7% Vietnamese, 1.3% Chinese, 1.3% Indian, 0.9% Pakistani,
0.4% Filipino, 0.3% Korean, 0.1% Japanese), while Pacific Islanders made up 0.1%. Individuals from some other race made up 15.2% of the city's population, of
which 0.2% were non-Hispanic. Individuals from two or more races made up 3.3% of the city. At the 2000 Census, there were 1,953,631 people and the population
density was 3,371.7 people per square mile (1,301.8/km²).
</item 50>
=== END ITEM id=799822d90762dd0e ===

=== ITEM id=1f363991d3bb5c60 ===
Gold sentences and facts:
Sentence 0: BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to fight him there.
  Fact 0.0: Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series "Smallville".
  Fact 0.1: Cosmic Boy (Rokk) was portrayed by actor Ryan Kennedy in Smallville.
  Fact 0.2: In the episode, Rokk is seen as the silent leader type.
  Fact 0.3: Rokk is the most determined of the group.
  Fact 0.4: Rokk comes the closest to killing Chloe Sullivan.
  Fact 0.5: Clark Kent stopped Rokk from killing Chloe Sullivan.
  Fact 0.6: Clark Kent informed Rokk that any Legion inspired by him should never resort to murder.
  Fact 0.7: The group defeats Brainiac by extracting him from Chloe.
  Fact 0.8: Rokk plays a crucial role in defeating Brainiac by magnetically extracting the particles of Brainiac from Chloe's body.
  Fact 0.9: Rokk changes the Legion rules accordingly.
  Fact 0.10: Just before he leaves, Rokk warns Clark of the days ahead and tells him to be careful.
  Fact 0.11: Lightning Lad calls Rokk "Cos" at one point in the episode.
  Fact 0.12: Rokk returns in the season finale to give Clark a new Legion ring.
  Fact 0.13: Clark's earlier Legion ring was destroyed in "Infamous".
  Fact 0.14: Rokk warns Clark that nothing can stop Doomsday from killing him.
  Fact 0.15: Rokk gives Clark the ring.
  Fact 0.16: Rokk tells Clark to send Doomsday to the future.
  Fact 0.17: The Legion is prepared to fight Doomsday in the future.
Sentence 1: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 1.0: Smallville is an American television series.
  Fact 1.1: Smallville was developed by writer-producers Alfred Gough and Miles Millar.
  Fact 1.2: Smallville is based on the DC Comics character Superman.
  Fact 1.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 1.4: Smallville was initially broadcast by The WB.
  Fact 1.5: Smallville premiered on October 16, 2001.
  Fact 1.6: After Smallville's fifth season, The WB and UPN merged to form The CW.
  Fact 1.7: The CW is the series' later United States broadcaster.
  Fact 1.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 1.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 1.10: The first four seasons focus on Clark and his friends in high school.
  Fact 1.11: After season five, Smallville ventures into adult settings.
  Fact 1.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 1.13: After season five, Smallville introduces other DC comic-book superheroes and villains.

Retrieved items:
<item 1>
Juggernaut (comics)
Juggernaut (Cain Marko) is a fictional character appearing in American comic books published by Marvel Comics. The character, who first appeared in "X-Men" #12
(July 1965), was created by writer Stan Lee and artist/co-writer Jack Kirby. He is the stepbrother of Professor X.
</item 1>

<item 2>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 2>

<item 3>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with The Invincible Iron Man # 1 (May 1968). The series' indicia gives its copyright
title Iron Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the
character with Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox,
and Thanos in issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel
Comics writers and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 3>

<item 4>
Ultimate Adventures
Ultimate Adventures was a six-issue comic book, written by Ron Zimmerman and drawn by Duncan Fegredo, and published by Marvel Comics. It starred Hawk-Owl and
Woody, two characters who were purposefully designed as blatant parodies of Batman and Robin. At the time of its publication, it was the only Ultimate title to
introduce characters who were not explicitly based on pre-existing Marvel characters. ("Ultimate Spider-Man" followed suit with Geldoff and the series "Ultimate
X-Men" has since added the characters of Syndicate and Magician.)
</item 4>

<item 5>
Marvel Comics
While no other Timely character would achieve the success of these "big three", some notable heroes—many of which continue to appear in modern-day retcon
appearances and flashbacks—include the Whizzer, Miss America, the Destroyer, the original Vision, and the Angel. Timely also published one of humor cartoonist
Basil Wolverton's best-known features, "Powerhouse Pepper", as well as a line of children's funny-animal comics featuring popular characters like Super Rabbit
and the duo Ziggy Pig and Silly Seal.
</item 5>

<item 6>
Iron Man
After issue # 99 (March 1968), the Tales of Suspense series was renamed Captain America. An Iron Man story appeared in the one - shot comic Iron Man and
Sub-Mariner (April 1968), before the ``Golden Avenger ''made his solo debut with Iron Man # 1 (May 1968). The series' indicia gives its copyright title Iron
Man, while the trademarked cover logo of most issues is The Invincible Iron Man. Artist George Tuska began a decade long association with the character with
Iron Man # 5 (Sept. 1968). Writer Mike Friedrich and artist Jim Starlin's brief collaboration on the Iron Man series introduced Mentor, Starfox, and Thanos in
issue # 55 (Feb. 1973). Friedrich scripted a metafictional story in which Iron Man visited the San Diego Comic Convention and met several Marvel Comics writers
and artists. He then wrote the multi-issue`` War of the Super-Villains'' storyline which ran through 1975.
</item 6>

<item 7>
Graph query row:
work: Smallville
date: 2001 -- 11
creator: Miles Millar
</item 7>

<item 8>
The Maxx
The Maxx is an American comic book series created by Sam Kieth in 1993 and originally published monthly by Image Comics, then collected in trade paperback by DC
Comic's Wildstorm imprint. Starting in November 2013, it has been republished by IDW with new colors and improved scans of the original artwork by Sam Kieth and
Jim Sinclair. The comic book, starring an eponymous purple hero, spawned an animated series on MTV. The first appearance of The Maxx was in "Primer" #5,
published by .
</item 8>

<item 9>
Cosmic Boy
BULLET::::- Cosmic Boy, along with Saturn Girl and Lightning Lad, made his live-action debut in the eleventh episode of the eighth season of the CW series
"Smallville", portrayed by actor Ryan Kennedy. In the episode, Rokk is seen as the silent leader type. The most determined of the group, Rokk comes the closest
to killing Chloe Sullivan, only to be stopped by Clark Kent, who informs Rokk that any Legion inspired by him should never resort to murder. When the group does
defeat Brainiac by extracting him from Chloe - Rokk playing a crucial role as he magnetically extracts the particles of Brainiac from her body - Rokk changes
the Legion rules accordingly. Just before he leaves, Rokk warns Clark of the days ahead, telling him to be careful. Though mainly referred to as Rokk, Lightning
Lad calls him "Cos" at one point in the episode. He later returns in the season finale to give Clark a new Legion ring after his was destroyed in "Infamous" and
warns him that nothing can stop Doomsday from killing him. He gives Clark the ring and tells him to send Doomsday to the future, as the Legion is prepared to
fight him there.
</item 9>

<item 10>
Graph query row:
work: Smallville
date: 2001 -- 11
creator: Alfred Gough
</item 10>
=== END ITEM id=1f363991d3bb5c60 ===
