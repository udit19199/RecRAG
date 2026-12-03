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

This file has 5 items.

=== ITEM id=b078ca6abb59c386 ===
Gold sentences and facts:
Sentence 0: Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB) for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in (RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series championship teams.
  Fact 0.0: Jorge Rafael Posada Villeta was born on August 17, 1971.
  Fact 0.1: Jorge Rafael Posada Villeta is a Puerto Rican former professional baseball catcher.
  Fact 0.2: Jorge Rafael Posada Villeta played 17 seasons in Major League Baseball for the New York Yankees.
  Fact 0.3: Posada recorded a .273 batting average during his career.
  Fact 0.4: Posada hit 275 home runs during his career.
  Fact 0.5: Posada had 1,065 runs batted in during his career.
  Fact 0.6: Posada was a switch hitter.
  Fact 0.7: Posada was a five-time All-Star.
  Fact 0.8: Posada won five Silver Slugger Awards.
  Fact 0.9: Posada was on the roster for four World Series championship teams.
Sentence 1: Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the Mohegan Sun Restaurant in center field.
  Fact 1.0: Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two-game exhibition series at the stadium in early April.
  Fact 1.1: The two-game exhibition series was against the Chicago Cubs.
  Fact 1.2: Grady Sizemore of the Indians was the first player to hit a grand slam off Yankee pitcher Dámaso Marte.
  Fact 1.3: The Indians and 2008 Cy Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10-2.
  Fact 1.4: Before the Yankees went to bat for the first time, the bat that Babe Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate.
  Fact 1.5: Jorge Posada hit the first Yankee home run in the new ballpark.
  Fact 1.6: Jorge Posada hit his first Yankee home run in the new ballpark off Lee in the same game.
  Fact 1.7: Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off the Mohegan Sun Restaurant in center field.
Sentence 2: Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City. It serves as the home ballpark for the New York Yankees of Major League Baseball (MLB), and is also the home park for New York City FC of Major League Soccer (MLS). The $2.3 billion stadium, built with $1.2 billion in public subsidies, replaced the original Yankee Stadium in 2009. It is located one block north of the original, on the 24 - acre (9.7 ha) former site of Macombs Dam Park; the 8 - acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.
  Fact 2.0: Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City.
  Fact 2.1: Yankee Stadium serves as the home ballpark for the New York Yankees of Major League Baseball.
  Fact 2.2: Yankee Stadium is also the home park for New York City FC of Major League Soccer.
  Fact 2.3: The Yankee Stadium cost $2.3 billion.
  Fact 2.4: The Yankee Stadium was built with $1.2 billion in public subsidies.
  Fact 2.5: The Yankee Stadium replaced the original Yankee Stadium in 2009.
  Fact 2.6: The new Yankee Stadium is located one block north of the original.
  Fact 2.7: The new Yankee Stadium is on the 24-acre (9.7 ha) former site of Macombs Dam Park.
  Fact 2.8: The 8-acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.

Retrieved items:
<item 1>
The Bronx
The Bronx is the home of the New York Yankees of Major League Baseball. The original Yankee Stadium opened in 1923 on 161st Street and River Avenue, a year that
saw the Yankees bring home their first of 27 World Series Championships. With the famous facade, the short right field porch and Monument Park, Yankee Stadium
has been home to many of baseball's greatest players including Babe Ruth, Lou Gehrig, Joe DiMaggio, Whitey Ford, Yogi Berra, Mickey Mantle, Reggie Jackson,
Derek Jeter and Mariano Rivera.
</item 1>

<item 2>
Yankee Stadium
Yankee Stadium is a stadium located in the Concourse neighborhood of the Bronx in New York City. It serves as the home ballpark for the New York Yankees of
Major League Baseball (MLB), and is also the home park for New York City FC of Major League Soccer (MLS). The $2.3 billion stadium, built with $1.2 billion in
public subsidies, replaced the original Yankee Stadium in 2009. It is located one block north of the original, on the 24 - acre (9.7 ha) former site of Macombs
Dam Park; the 8 - acre (3.2 ha) site of the original stadium is now a public park called Heritage Field.
</item 2>

<item 3>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 3>

<item 4>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City, the other being the New York
Mets of the National League. In the 1901 season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank
Farrell and Bill Devery purchased the franchise (which had ceased operations) and moved it to New York City, renaming the club the New York Highlanders. The
Highlanders were officially renamed the Yankees in 1913.
</item 4>

<item 5>
Chicago Cubs
On October 1, 1932, in game three of the World Series between the Cubs and the New York Yankees, Babe Ruth allegedly stepped to the plate, pointed his finger to
Wrigley Field's center field bleachers and hit a long home run to center. There is speculation as to whether the "facts" surrounding the story are true or not,
but nevertheless Ruth did help the Yankees secure a World Series win that year and the home run accounted for his 15th and last home run in the post season
before he retired in 1935.
</item 5>

<item 6>
New York Yankees
The New York Yankees are an American professional baseball team based in the New York City borough of the Bronx. The Yankees compete in Major League Baseball
(MLB) as a member club of the American League (AL) East division. They are one of two major league clubs based in New York City; the other club is the National
League (NL)'s New York Mets. In the season, the club began play in the AL as the Baltimore Orioles (no relation to the modern Baltimore Orioles). Frank Farrell
and Bill Devery purchased the franchise that had ceased operations and moved it to New York City, renaming the club the New York Highlanders. The Highlanders
were officially renamed the Yankees in .
</item 6>

<item 7>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 7>

<item 8>
New York Yankees
During the off - season, the Yankees retooled their roster with several star free agent acquisitions, including CC Sabathia, Mark Teixeira, and A.J. Burnett. At
the beginning of the 2009 season, the Yankees opened the new Yankee Stadium, located just a block north on River Avenue from their former home. The Yankees set
a major league record by playing error - free ball for 18 consecutive games from May 14 to June 1, 2009. The Yankees finished first in the AL East. In the ALDS
they defeated the Twins in a sweep before moving on to the ALCS where the Yankees defeated Angels in six games. They defeated the defending champions, the
Philadelphia Phillies, in Game 6 of the World Series 7 -- 3, to take the series 4 -- 2, their 27th World Series title.
</item 8>

<item 9>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 9>

<item 10>
Astrodome
On Opening Day, April 9, 1965, a sold - out crowd of 47,879 watched an exhibition game between the Houston Astros and the New York Yankees. President Lyndon B.
Johnson and his wife Lady Bird were in attendance, as well as Texas Governor John Connally and Houston Mayor Louie Welch. Governor Connally tossed out the first
ball for the first game ever played indoors. Dick ``Turk ''Farrell of the Astros threw the first pitch. Mickey Mantle had both the first hit (a single) and the
first home run in the Astrodome. The Astros beat the Yankees that night, 2 - 1.
</item 10>
=== END ITEM id=b078ca6abb59c386 ===

=== ITEM id=06f5f408e1631443 ===
Gold sentences and facts:
Sentence 0: Tamara Leitner (born July 3, 1972 in San Diego, California) is an investigative TV reporter and former reality television contestant.
  Fact 0.0: Tamara Leitner was born July 3, 1972 in San Diego, California.
  Fact 0.1: Tamara Leitner is an investigative TV reporter.
  Fact 0.2: Tamara Leitner is a former reality television contestant.
Sentence 1: As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400 people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9 people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino, 2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai). 0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
  Fact 1.0: The Census of 2010 counted 1,307,402 people living in the city of San Diego.
  Fact 1.1: San Diego's 2010 population represents an increase of just under 7% from 2000.
  Fact 1.2: San Diego had 1,223,400 people in 2000.
  Fact 1.3: San Diego had 450,691 households in 2000.
  Fact 1.4: San Diego had 271,315 families in 2000.
  Fact 1.5: The estimated city population of San Diego in 2009 was 1,306,300.
  Fact 1.6: The population density of San Diego was 3,771.9 people per square mile (1,456.4/km2).
  Fact 1.7: The racial makeup of San Diego was 45.1% White.
  Fact 1.8: The racial makeup of San Diego was 6.7% African American.
  Fact 1.9: The racial makeup of San Diego was 0.6% Native American.
  Fact 1.10: The racial makeup of San Diego was 15.9% Asian.
  Fact 1.11: Of San Diego's population, 5.9% were Filipino.
  Fact 1.12: Of San Diego's population, 2.7% were Chinese.
  Fact 1.13: Of San Diego's population, 2.5% were Vietnamese.
  Fact 1.14: Of San Diego's population, 1.3% were Indian.
  Fact 1.15: Of San Diego's population, 1.0% were Korean.
  Fact 1.16: Of San Diego's population, 0.7% were Japanese.
  Fact 1.17: Of San Diego's population, 0.4% were Laotian.
  Fact 1.18: Of San Diego's population, 0.3% were Cambodian.
  Fact 1.19: Of San Diego's population, 0.1% were Thai.
  Fact 1.20: The racial makeup of San Diego was 0.5% Pacific Islander.
  Fact 1.21: Of San Diego's population, 0.2% were Guamanian.
  Fact 1.22: Of San Diego's population, 0.1% were Samoan.
  Fact 1.23: Of San Diego's population, 0.1% were Native Hawaiian.
  Fact 1.24: The racial makeup of San Diego was 12.3% from other races.
  Fact 1.25: The racial makeup of San Diego was 5.1% from two or more races.
  Fact 1.26: The ethnic makeup of San Diego was 28.8% Hispanic or Latino (of any race).
  Fact 1.27: Of San Diego's population, 24.9% were Mexican American.
  Fact 1.28: Of San Diego's population, 0.6% were Puerto Rican.

Retrieved items:
<item 1>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 1>

<item 2>
Onamia, Minnesota
As of the census of 2010, there were 878 people, 349 households, and 167 families residing in the city. The population density was 914.6 inhabitants per square
mile (353.1/km2). There were 398 housing units at an average density of 414.6 per square mile (160.1/km2). The racial makeup of the city was 83.0% White, 2.3%
African American, 9.9% Native American, 0.7% Asian, 0.3% from other races, and 3.8% from two or more races. Hispanic or Latino of any race were 1.7% of the
population.
</item 2>

<item 3>
Altoona, Iowa
As of the census of 2000, there were 10,345 people, 3,850 households, and 2,895 families residing in the city. The population density was 1,835.4 people per
square mile (708.2/km²). There were 3,959 housing units at an average density of 557.3 per square mile (215.3/km²). The racial makeup of the city was 97.11%
White, 0.92% African American, 0.33% Native American, 0.46% Asian, 0.41% Pacific Islander, 0.77% from other races, and 1.20% from two or more races. Hispanic or
Latino of any race were 1.65% of the population.
</item 3>

<item 4>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 4>

<item 5>
Fontanelle, Iowa
As of the census of 2010, there were 672 people, 304 households, and 164 families residing in the city. The population density was 700.0 inhabitants per square
mile (270.3/km2). There were 336 housing units at an average density of 350.0 per square mile (135.1/km2). The racial makeup of the city was 99.7% White, 0.1%
from other races, and 0.1% from two or more races. Hispanic or Latino of any race were 0.6% of the population.
</item 5>

<item 6>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 6>

<item 7>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 7>

<item 8>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 8>

<item 9>
Munich
From only 24,000 inhabitants in 1700, the city population doubled about every 30 years. It was 100,000 in 1852, 250,000 in 1883 and 500,000 in 1901. Since then,
Munich has become Germany's third largest city. In 1933, 840,901 inhabitants were counted, and in 1957 over 1 million.
</item 9>

<item 10>
Melbourne
After a trend of declining population density since World War II, the city has seen increased density in the inner and western suburbs, aided in part by
Victorian Government planning, such as Postcode 3000 and Melbourne 2030 which have aimed to curtail urban sprawl. According to the Australian Bureau of
Statistics as of June 2013, inner city Melbourne had the highest population density with 12,400 people per km2. Surrounding inner city suburbs experienced an
increase in population density between 2012 and 2013; Carlton (9,000 people per km2) and Fitzroy (7,900).
</item 10>
=== END ITEM id=06f5f408e1631443 ===

=== ITEM id=4bb8b41ac70050d2 ===
Gold sentences and facts:
Sentence 0: Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr., painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film director George Lucas. W. E. B. Du Bois is also said to be a descendant.
  Fact 0.0: Several prominent Americans are descendants of Chretien du Bois.
  Fact 0.1: William Floyd Weld is a former governor of Massachusetts.
  Fact 0.2: William Floyd Weld is a descendant of Chretien du Bois.
  Fact 0.3: Marlon Brando, Jr. is an actor and a descendant of Chretien du Bois.
  Fact 0.4: Mary Cassatt is a painter and a descendant of Chretien du Bois.
  Fact 0.5: Maria Shriver is a journalist and a descendant of Chretien du Bois.
  Fact 0.6: Maria Shriver is the wife of California governor Arnold Schwarzenegger.
  Fact 0.7: Samuel Walton is a descendant of Chretien du Bois.
  Fact 0.8: General George Smith Patton III is a descendant of Chretien du Bois.
  Fact 0.9: George Lucas is a film director and a descendant of Chretien du Bois.
Sentence 1: The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman, and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
  Fact 1.0: W. E. B. Du Bois is said to be a descendant of Chretien du Bois.

Retrieved items:
<item 1>
The 6th Day
The 6th Day is a 2000 American science fiction action film directed by Roger Spottiswoode and starring Arnold Schwarzenegger, Tony Goldwyn, Michael Rapaport and
Robert Duvall. In the film, a family man of the future is illegally cloned by accident as part of a vast conspiracy involving a shady billionaire businessman,
and is thrust into a struggle to clear his name and protect his family from the conspirators who seek to keep the cloning a secret. The title refers to the
Christian Genesis creation narrative, where God created mankind on the sixth day. The film was Terry Crews' acting debut.
</item 1>

<item 2>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over
one million votes. In recent years, many commentators have seen Schwarzenegger as moving away from the right and towards the center of the political spectrum.
After hearing a speech by Schwarzenegger at the 2006 Martin Luther King, Jr. breakfast, San Francisco mayor Gavin Newsom said that, "[H]e's becoming a Democrat
[… H]e's running back, not even to the center. I would say center-left".
</item 2>

<item 3>
Arnold Schwarzenegger
Schwarzenegger explained his actions by referring to the fact that his only duty as Governor of California was to prevent an error in the judicial system.
</item 3>

<item 4>
Conan the Barbarian (1982 film)
Schwarzenegger performed most of his own stunts, and two types of swords, costing $10,000 each, were forged for his character. The editing process took over a
year and several violent scenes were cut.
</item 4>

<item 5>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 5>

<item 6>
Arnold Schwarzenegger
On September 27, 2006 Schwarzenegger signed a bill creating the nation's first cap on greenhouse gas emissions. The law set new regulations on the amount of
emissions utilities, refineries and manufacturing plants are allowed to release into the atmosphere. Schwarzenegger also signed a second global warming bill
that prohibits large utilities and corporations in California from making long-term contracts with suppliers who do not meet the state's greenhouse gas emission
standards. The two bills are part of a plan to reduce California's emissions by 25 percent to 1990s levels by 2020. In 2005, Schwarzenegger issued an executive
order calling to reduce greenhouse gases to 80 percent below 1990 levels by 2050.
</item 6>

<item 7>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over 1
million votes. Around this time, many commentators saw Schwarzenegger as moving away from the right and towards the center of the political spectrum. After
hearing a speech by Schwarzenegger at the 2006 Martin Luther King Jr. breakfast, San Francisco mayor Gavin Newsom said that "[H]e's becoming a Democrat [...
H]e's running back, not even to the center. I would say center-left".
</item 7>

<item 8>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 8>

<item 9>
Arnold Schwarzenegger
In 1968, Schwarzenegger and fellow bodybuilder Franco Columbu started a bricklaying business. The business flourished thanks to the pair's marketing savvy and
an increased demand following the 1971 San Fernando earthquake. Schwarzenegger and Columbu used profits from their bricklaying venture to start a mail order
business, selling bodybuilding and fitness-related equipment and instructional tapes.
</item 9>

<item 10>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 10>
=== END ITEM id=4bb8b41ac70050d2 ===

=== ITEM id=cd4031b638bd4052 ===
Gold sentences and facts:
Sentence 0: Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father, a priest at the church of the All-Holy, or with one of the aged widows."
  Fact 0.0: Blessed John the Hairy, also known as John the Merciful of Rostov, was a holy fool (Yurodivy) of the Russian Orthodox Church.
  Fact 0.1: Blessed John the Hairy was a holy fool in the second half of the 16th century.
  Fact 0.2: Blessed John the Hairy endured a great many trials in his lifetime.
  Fact 0.3: Blessed John the Hairy did not have a permanent shelter.
  Fact 0.4: At times Blessed John the Hairy took his rest at the house of his spiritual Father, a priest at the church of the All-Holy.
  Fact 0.5: At times Blessed John the Hairy took his rest with one of the aged widows.
Sentence 1: Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake Nero, northeast of Moscow. Population:
  Fact 1.0: Rostov is a town in Yaroslavl Oblast, Russia.
  Fact 1.1: Rostov is one of the oldest towns in Russia.
  Fact 1.2: Rostov is a tourist center of the Golden Ring.
  Fact 1.3: Rostov is located on the shores of Lake Nero.
  Fact 1.4: Rostov is located northeast of Moscow.

Retrieved items:
<item 1>
Rostov
Rostov () is a town in Yaroslavl Oblast, Russia, one of the oldest in the country and a tourist center of the Golden Ring. It is located on the shores of Lake
Nero, northeast of Moscow. Population:
</item 1>

<item 2>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 2>

<item 3>
Dmitry Borisovich
Dmitry Borisovich (; 11 September 1253, Rostov – 1294, Rostov) was a Russian nobleman. He was the eldest of the three sons of Prince Rostov Boris Vasylkovych
from his marriage to Princess Maria Yaroslavna of Murom. He was Prince of Rostov (1278–1286 and 1288–1294) and Prince of Uglich (1285–1288).
</item 3>

<item 4>
Abraham A. Haring House
Abraham A. Haring House is located in Rockleigh, Bergen County, New Jersey, United States. The house was built in 1758 and was added to the National Register of
Historic Places on January 10, 1983.
</item 4>

<item 5>
Yaroslavl
Yaroslavl () is a city and the administrative center of Yaroslavl Oblast, Russia, located northeast of Moscow. The historic part of the city, a World Heritage
Site, is located at the confluence of the Volga and the Kotorosl Rivers. It is one of the Golden Ring cities, a group of historic cities northeast of Moscow
that have played an important role in Russian history. In 2010, the city had a population of 591,486.
</item 5>

<item 6>
John the Hairy
Blessed John the Hairy (, also known as John the Merciful of Rostov) was a holy fool (Yurodivy), of the Russian Orthodox Church in the second half of the 16th
century. He endured a great many trials in his lifetime. "He did not have a permanent shelter, and at times took his rest at the house of his spiritual Father,
a priest at the church of the All-Holy, or with one of the aged widows."
</item 6>

<item 7>
John, King of England
Henry II wanted to secure the southern borders of Aquitaine and decided to betroth his youngest son to Alais, the daughter and heiress of Humbert III of Savoy.
As part of this agreement John was promised the future inheritance of Savoy, Piedmont, Maurienne, and the other possessions of Count Humbert. For his part in
the potential marriage alliance, Henry II transferred the castles of Chinon, Loudun and Mirebeau into John's name; as John was only five years old his father
would continue to control them for practical purposes. Henry the Young King was unimpressed by this; although he had yet to be granted control of any castles in
his new kingdom, these were effectively his future property and had been given away without consultation. Alais made the trip over the Alps and joined Henry
II's court, but she died before marrying John, which left the prince once again without an inheritance.
</item 7>

<item 8>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 8>

<item 9>
John, King of England
The character of John's relationship with his second wife, Isabella of Angoulême, is unclear. John married Isabella whilst she was relatively young – her exact
date of birth is uncertain, and estimates place her between at most 15 and more probably towards nine years old at the time of her marriage.[nb 15] Even by the
standards of the time, Isabella was married whilst very young. John did not provide a great deal of money for his wife's household and did not pass on much of
the revenue from her lands, to the extent that historian Nicholas Vincent has described him as being "downright mean" towards Isabella. Vincent concluded that
the marriage was not a particularly "amicable" one. Other aspects of their marriage suggest a closer, more positive relationship. Chroniclers recorded that John
had a "mad infatuation" with Isabella, and certainly John had conjugal relationships with Isabella between at least 1207 and 1215; they had five children. In
contrast to Vincent, historian William Chester Jordan concludes that the pair were a "companionable couple" who had a successful marriage by the standards of
the day.
</item 9>

<item 10>
Hammertown, Ontario
Hammertown is a community located in the township of King, in Ontario, Canada, near the intersection of the 12th concession and 17th sideroad. It was once a
small hamlet which had a general store, blacksmith shop, a schoolhouse, and a post office. People who live in Hammertown provision most of their goods and
services from Nobleton, Bolton or Schomberg.
</item 10>
=== END ITEM id=cd4031b638bd4052 ===

=== ITEM id=86b68c61fc7988f1 ===
Gold sentences and facts:
Sentence 0: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 0.0: Martin Luther was harsh in his polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 0.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils.
  Fact 0.2: Theologians appear to agree that Luther adhered to the dogmas of the church.
  Fact 0.3: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 0.4: Luther held fast to the belief that Mary was the Theotokos, or Mother of God.
  Fact 0.5: Special attention is given to the assertion that Luther, some three hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view.
  Fact 0.6: Pope Pius IX dogmatized the Immaculate Conception in 1854.
  Fact 0.7: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 0.8: At that time, the Immaculate Conception was undefined in the Church.
  Fact 0.9: Others maintain that Luther maintained the sinlessness of Mary throughout her life.
  Fact 0.10: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 0.11: Luther later stated that the Bible did not say anything about the Assumption of Mary.
  Fact 0.12: Luther later stopped celebrating the feast of the Assumption.
  Fact 0.13: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 0.14: Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics.
  Fact 0.15: Luther's views on Mary are intimately linked to his Christocentric theology.
  Fact 0.16: Luther's views on Mary are linked to the consequences of his Christocentric theology for liturgy and piety.
  Fact 0.17: Luther, while revering Mary, came to criticize the 'Papists' for blurring the line between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature.
  Fact 0.18: Luther considered the Roman Catholic practice of celebrating saints' days to be idolatry.
  Fact 0.19: Luther considered the Roman Catholic practice of making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 0.20: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon.
  Fact 0.21: The sermon was preached at Wittenberg only a month before Luther's death.
Sentence 1: Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
  Fact 1.0: Medardo Joseph Mazombwe was born on 24 September 1931.
  Fact 1.1: Medardo Joseph Mazombwe died on 29 August 2013.
  Fact 1.2: Medardo Joseph Mazombwe was a Cardinal of the Catholic Church.
  Fact 1.3: Medardo Joseph Mazombwe was the former Archbishop of the Roman Catholic Archdiocese of Lusaka (1996–2006).
  Fact 1.4: Medardo Joseph Mazombwe was Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation would come to incorporate doctrinal changes such as complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation would come to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these changes was theological.
  Fact 2.8: Many other factors played a part in these changes.
  Fact 2.9: Other factors included the rise of nationalism.
  Fact 2.10: Other factors included the Western Schism that eroded loyalty to the Papacy.
  Fact 2.11: Other factors included the perceived corruption of the Roman Curia.
  Fact 2.12: Other factors included the impact of humanism.
  Fact 2.13: Other factors included the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 3.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 3.1: The neighboring districts of Wittenberg are, from west clockwise, Anhalt-Bitterfeld.
  Fact 3.2: Dessau-Roßlau is a district-free city neighboring Wittenberg.
  Fact 3.3: Potsdam-Mittelmark is a neighboring district of Wittenberg.
  Fact 3.4: Teltow-Fläming is a neighboring district of Wittenberg.
  Fact 3.5: Elbe-Elster in Brandenburg is a neighboring district of Wittenberg.
  Fact 3.6: Nordsachsen in the Free State of Saxony is a neighboring district of Wittenberg.

Retrieved items:
<item 1>
Marira
Marira is a village in the rural areas of Shurugwi, Midlands Province, Zimbabwe, 25 km southeast of Shurugwi along the main road to Masvingo, Beit Bridge from
Gweru thereby linking it with main cities of Zimbabwe and other neighbouring countries in the region notably South Africa and Botswana. Of all the rural areas
in Shurugwi, this has been strategically located. The first people to stay here were settled by the white settlers from the British South Africa Company who
were coming from South Africa commonly known in the local language as "Majoni" after they were forcibly removed from their lands during the 19th century.
"Mujoni" was someone from Johannesburg which locally is shortened 'Joni' just like 'muzulu' for a Zulu speaking person, " for someone from Zambia etc. "Majoni"
when they are many.
</item 1>

<item 2>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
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
Joseph Abiodun Adetiloye
Joseph Abiodun Adetiloye (Odo-Owa, Ekiti State, 25 December 1929 - Odo-Owa, Ekiti State, 14 December 2012) was the former Primate of the Church of Nigeria. He
was married briefly for 11 months, until his wife's death in 1968; they had a son.
</item 4>

<item 5>
Morrumbene District
Morrumbene District is a district of Inhambane Province in south-east Mozambique. Its principal town is Morrumbene. The district is located at the east of the
province and borders with Massinga District in the north, Homoine District in the south, and with Funhalouro District in the west. In the east, the district is
bounded by the Indian Ocean. The area of the district is . In terms of the area, this is the biggest district of Inhambane Province. It has a population of
124,471 .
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
Medardo Joseph Mazombwe
Medardo Joseph Mazombwe (24 September 1931 – 29 August 2013) was a Cardinal of the Catholic Church. He was the former Archbishop of the Roman Catholic
Archdiocese of Lusaka (1996–2006) and Bishop of the Roman Catholic Diocese of Chipata (1970–1996).
</item 7>

<item 8>
Zhejiang
The rapid development of religions in Zhejiang has driven the local committee of ethnic and religious affairs to enact measures to rationalise them in 2014,
variously named "Three Rectifications and One Demolition" operations or "Special Treatment Work on Illegally Constructed Sites of Religious and Folk Religion
Activities" according to the locality. These regulations have led to cases of demolition of churches and folk religion temples, or the removal of crosses from
churches' roofs and spires. An exemplary case was that of the Sanjiang Church.
</item 8>

<item 9>
Catholic Church in Lesotho
Many Christians still practice their traditional cultural beliefs and rituals along with Christianity. The Catholic Church has fused some aspects of local
culture into its services. For example, the singing of hymns during services has developed into a local and traditional way of singing (a repetitive call and
response style) in Sesotho, the indigenous language, as well as English. In addition priests are seen dressed in local dress during services.
</item 9>

<item 10>
Graph query row:
person: Martin Luther King Jr.
relationship: RELATED_TO
related_entity: 2006 Martin Luther King Jr. breakfast
place: Wittenberg
location_hierarchy: ['Wittenberg', 'Saxony-Anhalt']
</item 10>
=== END ITEM id=86b68c61fc7988f1 ===
