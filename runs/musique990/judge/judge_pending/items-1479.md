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

This file has 1 items.

=== ITEM id=6699689bd08c921f ===
Gold sentences and facts:
Sentence 0: Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
  Fact 0.0: Alcohol may be sold between 5am and 1am each day of the week.
  Fact 0.1: On New Year's Day, alcohol may be sold until 2 a.m.
Sentence 1: The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
  Fact 1.0: The Handmaid's Tale is a dystopian novel.
  Fact 1.1: The Handmaid's Tale is written by Canadian author Margaret Atwood.
  Fact 1.2: The Handmaid's Tale was originally published in 1985.
  Fact 1.3: The Handmaid's Tale is set in a near-future New England.
  Fact 1.4: The Handmaid's Tale is set in a totalitarian, Christian theonomy that has overthrown the United States government.
  Fact 1.5: The Handmaid's Tale focuses on the journey of the handmaid Offred.
  Fact 1.6: The name Offred derives from the possessive form 'of Fred'.
  Fact 1.7: Handmaids are forbidden to use their birth names.
  Fact 1.8: Handmaids must echo the male, or master, for whom they serve.
Sentence 2: The states of New England have a combined area of 71,991.8 square miles (186,458 km), making the region slightly larger than the state of Washington and larger than England. Maine alone constitutes nearly one - half of the total area of New England, yet is only the 39th - largest state, slightly smaller than Indiana. The remaining states are among the smallest in the U.S., including the smallest state -- Rhode Island.
  Fact 2.0: The states of New England have a combined area of 71,991.8 square miles (186,458 km).
  Fact 2.1: New England is slightly larger than the state of Washington.
  Fact 2.2: New England is larger than England.
  Fact 2.3: Maine alone constitutes nearly one-half of the total area of New England.
  Fact 2.4: Maine is only the 39th-largest state.
  Fact 2.5: Maine is slightly smaller than Indiana.
  Fact 2.6: The remaining New England states are among the smallest in the U.S.
  Fact 2.7: Rhode Island is the smallest state.

Retrieved items:
<item 1>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 1>

<item 2>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 2>

<item 3>
Piper Chapman
Piper Elizabeth Chapman is a fictional character (played by Taylor Schilling) and the protagonist of the Netflix series Orange Is the New Black. She is based on
Piper Kerman, author of the non-fiction book Orange Is the New Black: My Year in a Women's Prison, upon which the series is based. Schilling was nominated for
awards in both comedy and drama categories for this role.
</item 3>

<item 4>
American Stores
American Stores Company was an American public corporation and a holding company which ran chains of supermarkets and drugstores in the United States from 1917
through 1999. The company was incorporated in 1917 when The Acme Tea Company merged with four small Philadelphia, Pennsylvania area grocery stores "(Childs,
George Dunlap, Bell Company," and "A House That Quality Built)" to form American Stores. In the following eight decades, the company would expand to 1,575 food
and drugstores in 38 states with $20 billion in annual sales in 1998.
</item 4>

<item 5>
Winter Saloon
The Winter Saloon, also known as Harm's Bar, is a historic structure in Norwood Young America, Minnesota, United States. The building was placed on the National
Register of Historic Places (NRHP) on January 4, 1980.
</item 5>

<item 6>
Valley Girls
``Valley Girls ''provides insight on the mysterious past of character Lily van der Woodsen (played by Kelly Rutherford as an adult and Brittany Snow as a
teenager) through a series of flashbacks to her life as a teenager in the 1980s. In the past, Lily runs away from her wealthy parents to live in the San
Fernando Valley with her sister Carol Rhodes (Krysten Ritter), the black sheep of the family. In the present, Lily's daughter Serena van der Woodsen (Blake
Lively) rebels against her mother while her classmates prepare for the Prom. The episode introduces the main cast of Valley Girls as guest actors.
</item 6>

<item 7>
Downton Abbey
The series, set in the fictional Yorkshire country estate of Downton Abbey between 1912 and 1926, depicts the lives of the aristocratic Crawley family and their
domestic servants in the post-Edwardian era -- with the great events in history having an effect on their lives and on the British social hierarchy. Events
depicted throughout the series include news of the sinking of the RMS Titanic in the first series; the outbreak of the First World War, the Spanish influenza
pandemic, and the Marconi scandal in the second series; the Irish War of Independence leading to the formation of the Irish Free State in the third series; the
Teapot Dome scandal in the fourth series; and the British general election of 1923, the Jallianwala Bagh massacre, and the Beer Hall Putsch in the fifth series.
The sixth and final series introduces the rise of the working class during the interwar period and hints towards the eventual decline of the British
aristocracy.
</item 7>

<item 8>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 8>

<item 9>
Guinness Brewery
Originally leased in 1759 to Arthur Guinness at IR £45 (Irish pounds) per year for 9,000 years, St. James' Gate has been the home of Guinness ever since. It
became the largest brewery in Ireland in 1838, and the largest in the world by 1886, with an annual output of 1.2 million barrels. Although no longer the
largest brewery in the world, it is still the largest brewer of stout in the world. The company has since bought out the originally leased property, and during
the 19th and early 20th centuries the brewery owned most of the buildings in the surrounding area, including many streets of housing for brewery employees, and
offices associated with the brewery. The brewery also made all of its own power using its own power plant.
</item 9>

<item 10>
Concluding
Concluding is a novel by British writer Henry Green first published in 1948. It is set entirely on the expansive and idyllic premises of a state-run institution
for girls somewhere in rural England and chronicles the events of one summer's day—a Wednesday, and "Founder's Day"—in the lives of the staff, the students, and
several other people living on the grounds. During that day, two girls go missing.
</item 10>

<item 11>
Daylight saving time in the United States
In the U.S., daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00
a.m. local time. With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward
from 2: 00 a.m. to 3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every
year, about 65% of the entire year.
</item 11>

<item 12>
Margo Burns
Margo Burns is a historian (A.B., Mount Holyoke College, 1980, M.A., University of New Hampshire, 1991) specializing in the Salem witch trials and related
events, especially those in North Andover. She is an Associate Editor and Project Manager of the book "Records of the Salem Witch-Hunt" (Bernard Rosenthal,
Editor, Cambridge University Press, 2009). She resides in New Hampshire.
</item 12>

<item 13>
The Handmaid's Tale (TV series)
In the near future, fertility rates collapse as a result of sexually transmitted diseases and environmental pollution. With this chaos in place, the
totalitarian, Christian theonomic government of ``Gilead ''establishes rule in the former United States in the aftermath of a civil war. Society is organized by
power - hungry leaders along a new, militarized, hierarchical regime of fanaticism and newly created social classes, in which women are brutally subjugated, and
by law are not allowed to work, own property, handle money, or read. Worldwide infertility has resulted in the conscription of the few remaining fertile women
in Gilead, called handmaids, according to an`` extremist interpretation'' of a Biblical account. They are assigned to the homes of the ruling elite, where they
must submit to ritualized rape with their male masters in order to become pregnant and bear children for those men and their wives.
</item 13>

<item 14>
Autumn
In North America, traditionally autumn starts on September 21 and ends on December 21. It is considered to start with the September equinox (21 to 24 September)
and end with the winter solstice (21 or 22 December). Popular culture in the United States associates Labor Day, the first Monday in September, as the end of
summer and the start of autumn; certain summer traditions, such as wearing white, are discouraged after that date. As daytime and nighttime temperatures
decrease, trees shed their leaves. In traditional East Asian solar term, autumn starts on or around 8 August and ends on or about 7 November. In Ireland, the
autumn months according to the national meteorological service, Met Éireann, are September, October and November. However, according to the Irish Calendar,
which is based on ancient Gaelic traditions, autumn lasts throughout the months of August, September and October, or possibly a few days later, depending on
tradition. In Australia and New Zealand, autumn officially begins on 1 March and ends on 31 May.
</item 14>

<item 15>
Eighteenth Amendment to the United States Constitution
The Eighteenth Amendment (Amendment XVIII) of the United States Constitution effectively established the prohibition of alcoholic beverages in the United States
by declaring the production, transport, and sale of alcohol (though not the consumption or private possession) illegal. The separate Volstead Act set down
methods for enforcing the Eighteenth Amendment, and defined which ``intoxicating liquors ''were prohibited, and which were excluded from prohibition (e.g., for
medical and religious purposes). The Amendment was the first to set a time delay before it would take effect following ratification, and the first to set a time
limit for its ratification by the states. The requisite number of states had ratified it by January 16, 1919, with the amendment taking effect on January 16,
1920.
</item 15>

<item 16>
This Is Us
Most episodes feature a storyline taking place in the present (2016 -- 2018, contemporaneous with airing) and a storyline taking place at a set time in the
past; but some episodes are set in one time period or use multiple flashback time periods. Flashbacks often focus on Jack and Rebecca c. 1980 both before and
after their babies' birth, or on the family when the Big Three are children (at least ages 8 -- 10) or adolescents; these scenes usually take place in
Pittsburgh, where the Big Three are born and raised. Various other time periods and locations have also served as settings. Recently, the show has flashed back
to follow the lives of newer characters, such as Randall's foster child, Deja. As adults, Kate lives in Los Angeles, Randall and his family are in New Jersey,
and Kevin relocates from Los Angeles to New York City.
</item 16>

<item 17>
Beer
The process of making beer is known as brewing. A dedicated building for the making of beer is called a brewery, though beer can be made in the home and has
been for much of its history. A company that makes beer is called either a brewery or a brewing company. Beer made on a domestic scale for non-commercial
reasons is classified as homebrewing regardless of where it is made, though most homebrewed beer is made in the home. Brewing beer is subject to legislation and
taxation in developed countries, which from the late 19th century largely restricted brewing to a commercial operation only. However, the UK government relaxed
legislation in 1963, followed by Australia in 1972 and the US in 1978, allowing homebrewing to become a popular hobby.
</item 17>

<item 18>
The Gospel Bill Show
The Gospel Bill Show is a Christian-values based television show that was produced by Willie George Ministries from June 4, 1981 to May 12, 1993. (Later
episodes were titled as Adventures in Dry Gulch but featured the same characters and premise.)
</item 18>

<item 19>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 19>

<item 20>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 20>

<item 21>
Valley Girls
"Valley Girls" is the twenty-fourth episode of the second season of The CW television series "Gossip Girl". The episode served as a backdoor pilot for a
potential "Gossip Girl" spin-off series set in the 1980s, entitled "Valley Girls". The episode was directed by Mark Piznarski and written by Josh Schwartz and
Stephanie Savage (this was the first episode of the series since "Much 'I Do' About Nothing" to be co-written by Schwartz). It was filmed on location in New
York City, New York and in Los Angeles, California. References to elements of 1980s popular culture were heavily accentuated in the episode, which the producers
hoped would bridge the generation gap between the characters and audience. "Valley Girls" aired on the CW in the United States on May 11, 2009 and was viewed
live by an audience of 2.31 million Americans. Although the episode received generally positive reviews, the spin-off series was not picked up.
</item 21>

<item 22>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 22>

<item 23>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 23>

<item 24>
Ocean City, New Jersey
Known as a family - oriented seaside resort, Ocean City has prohibited the sale of alcoholic beverages within its limits since its founding in 1879, offering
miles of guarded beaches, a boardwalk that stretches for 2.5 miles (4.0 km), and a downtown shopping and dining district.
</item 24>

<item 25>
Daylight saving time by country
Australia Oceania Austral / South First Sunday October First Sunday April Main article: Daylight saving time in Australia DST used only in Australian Capital
Territory, Jervis Bay Territory, New South Wales, Victoria, Tasmania, South Australia and Lord Howe Island.
</item 25>

<item 26>
Gregorian calendar
Easter was the Sunday after the 15th day of this moon, whose 14th day was allowed to precede the equinox. Where the two systems produced different dates there
was generally a compromise so that both churches were able to celebrate on the same day. By the 10th century all churches (except some on the eastern border of
the Byzantine Empire) had adopted the Alexandrian Easter, which still placed the vernal equinox on 21 March, although Bede had already noted its drift in 725—it
had drifted even further by the 16th century.
</item 26>

<item 27>
Beer
Additional fermentable sugars are sometimes added to increase alcohol content, and enzymes are often added to the wort for certain styles of beer (primarily
"light" beers) to convert more complex carbohydrates (starches) to fermentable sugars. Alcohol is a by-product of yeast metabolism and is toxic to the yeast in
higher concentrations; typical brewing yeast cannot survive at alcohol concentrations above 12% by volume. Low temperatures and too little fermentation time
decreases the effectiveness of yeasts and consequently decreases the alcohol content.
</item 27>

<item 28>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 28>

<item 29>
Daylight saving time
Start and end dates vary with location and year. Since 1996 European Summer Time has been observed from the last Sunday in March to the last Sunday in October;
previously the rules were not uniform across the European Union. Starting in 2007, most of the United States and Canada observe DST from the second Sunday in
March to the first Sunday in November, almost two-thirds of the year. The 2007 US change was part of the Energy Policy Act of 2005; previously, from 1987
through 2006, the start and end dates were the first Sunday in April and the last Sunday in October, and Congress retains the right to go back to the previous
dates now that an energy-consumption study has been done. Proponents for permanently retaining November as the month for ending DST point to Halloween as a
reason to delay the change in order to allow extra daylight for the evening of October 31.
</item 29>

<item 30>
Daylight saving time
In the case of the United States where a one-hour shift occurs at 02:00 local time, in spring the clock jumps forward from the last moment of 01:59 standard
time to 03:00 DST and that day has 23 hours, whereas in autumn the clock jumps backward from the last moment of 01:59 DST to 01:00 standard time, repeating that
hour, and that day has 25 hours. A digital display of local time does not read 02:00 exactly at the shift to summer time, but instead jumps from 01:59:59.9
forward to 03:00:00.0.
</item 30>

<item 31>
Beer
Beer ranges from less than 3% alcohol by volume (abv) to around 14% abv, though this strength can be increased to around 20% by re-pitching with champagne
yeast, and to 55% abv by the freeze-distilling process. The alcohol content of beer varies by local practice or beer style. The pale lagers that most consumers
are familiar with fall in the range of 4–6%, with a typical abv of 5%. The customary strength of British ales is quite low, with many session beers being around
4% abv. In Belgium, some beers, such as table beer are of such low alcohol content (1%–4%) that they are served instead of soft drinks in some schools.The
alcohol in beer comes primarily from the metabolism of sugars that are produced during fermentation. The quantity of fermentable sugars in the wort and the
variety of yeast used to ferment the wort are the primary factors that determine the amount of alcohol in the final beer.
</item 31>

<item 32>
Daylight saving time in the United States
By the Energy Policy Act of 2005, daylight saving time (DST) was extended in the United States beginning in 2007. As from that year, DST begins on the second
Sunday of March and ends on the first Sunday of November. In years when April 1 falls on Monday through Wednesday, these changes result in a DST period that is
five weeks longer; in all other years the DST period is instead four weeks longer. In 2008 daylight saving time ended at 2: 00 a.m. DST (0200) (1: 00 a.m. ST)
on Sunday, November 2, and in 2009 it began at 2: 00 a.m. (3: 00 a.m. DST) on Sunday, March 8. Wyoming Senator Michael Enzi and Michigan Representative Fred
Upton advocated the extension from October into November especially to allow children to go trick - or - treating in more daylight.
</item 32>

<item 33>
Westworld (TV series)
Nolan and Joy serve as executive producers, along with J.J. Abrams, Jerry Weintraub, and Bryan Burk. The first season was broadcast between October 2 and
December 4, 2016; it comprised ten episodes. In November 2016, HBO renewed the series for a ten - episode second season, which was broadcast from April 22 to
June 24, 2018. Westworld's debut on HBO had the network's highest viewership ratings for a premiere since the first episode of True Detective in 2014. Moreover,
the series ranks as the most - watched first season of any HBO original series. On May 1, 2018, Westworld was renewed for a third season.
</item 33>

<item 34>
Beer
The alcohol in beer comes primarily from the metabolism of sugars that are produced during fermentation. The quantity of fermentable sugars in the wort and the
variety of yeast used to ferment the wort are the primary factors that determine the amount of alcohol in the final beer. Additional fermentable sugars are
sometimes added to increase alcohol content, and enzymes are often added to the wort for certain styles of beer (primarily "light" beers) to convert more
complex carbohydrates (starches) to fermentable sugars. Alcohol is a by-product of yeast metabolism and is toxic to the yeast; typical brewing yeast cannot
survive at alcohol concentrations above 12% by volume. Low temperatures and too little fermentation time decreases the effectiveness of yeasts and consequently
decreases the alcohol content.
</item 34>

<item 35>
Big Little Lies (TV series)
Reese Witherspoon as Madeline Martha Mackenzie Nicole Kidman as Celeste Wright Shailene Woodley as Jane Chapman Alexander Skarsgård as Perry Wright, Celeste's
husband Adam Scott as Ed Mackenzie, Madeline's husband Zoë Kravitz as Bonnie Carlson, Nathan's second wife James Tupper as Nathan Carlson, Madeline's ex-husband
Jeffrey Nordling as Gordon Klein, Renata's husband Laura Dern as Renata Klein Kathryn Newton as Abigail Carlson (season 2, recurring season 1), Madeline's elder
daughter Sarah Sokolovic as Tori Bachman (season 2, recurring season 1) Meryl Streep as Mary Louise Wright (season 2), Perry's mother Crystal Fox as Elizabeth
Howard (season 2)
</item 35>

<item 36>
New Albin, Iowa
New Albin is a city in Iowa Township, Allamakee County, Iowa, United States. It is the farthest northeast town in Iowa, located on the Mississippi River and the
Minnesota border. The population was 522 at the 2010 census.
</item 36>

<item 37>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 37>

<item 38>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name derives
from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 38>

<item 39>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 39>

<item 40>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 40>

<item 41>
Challenge 21
Challenge 21 and Challenge 25 are part of a scheme in the United Kingdom, introduced by the British Beer and Pub Association (BBPA), with the intention of
preventing young people gaining access to age restricted products including cigarettes and alcoholic beverages. Under the scheme, customers attempting to buy
age - restricted products are asked to prove their age if in the retailer's opinion they look under 21 or 25, even though the minimum age to buy alcohol and
cigarettes in the UK is 18.
</item 41>

<item 42>
Boston
Various LGBT publications serve the city's large LGBT (lesbian, gay, bisexual and transgender) community such as The Rainbow Times, the only minority and
lesbian-owned LGBT newsmagazine. Founded in 2006, The Rainbow Times is now based out of Boston, but serves all of New England.
</item 42>

<item 43>
Stargate Atlantis (season 1)
The first season of the television series "Stargate Atlantis" commenced airing on the Sci Fi Channel in the United States on July 16, 2004, concluded on The
Movie Network in Canada on January 31, 2005, and contained 20 episodes. The show was a spin off of sister show, "Stargate SG-1". "Stargate Atlantis"
re-introduced supporting characters from the "SG-1" universe, such as Elizabeth Weir and Rodney McKay among others. The show also included new characters such
as Teyla Emmagan and John Sheppard. The first season is about a military-science expedition team discovering Atlantis and exploring the Pegasus Galaxy. However,
there is no way to return home, and they inadvertently wake a hostile alien race known as the Wraith, whose primary goal is to gather a fleet to invade Atlantis
and find their new "feeding ground", Earth.
</item 43>

<item 44>
Time in New Zealand
During summer months -- from the last Sunday in September until the first Sunday in April -- daylight saving time is observed and clocks are advanced one hour.
New Zealand Daylight Time (NZDT) is 13 hours ahead of UTC, and Chatham Daylight Time (CHADT) 13 hours 45 minutes ahead.
</item 44>

<item 45>
Normal (New Girl)
After ``Normal ''aired, internet sources began to summarize the rules for True American, which the characters described as a mix of a drinking game and Candy
Land where the floor is lava; it also involves shouting the names of American presidents. The idea of True American came from a New Girl writer who played a
similar game in college. As she could not remember the game's exact rules, the writers focused on making the game as funny on the page as possible, but only
established chanting`` JFK! FDR!'' and walking on chairs. As the cast did not understand the game during shooting, the writers created more rules on the spot,
advised the actors to ``have fun, dig in, jump in ''and play it as if`` they'd been playing this thing for years and years and years.'' The high - energy feel
of the game and the amounts of coverage made filming True American more challenging for the actors than normal episodes. Producers Dave Finkel, Brett Baer, and
writer Luvh Rakhe, came up with most of the obscure American history facts, but much was cut from the finished episode.
</item 45>

<item 46>
Beth Greene
Beth Greene is a fictional character from the American horror drama television series The Walking Dead, created by season two showrunner Glen Mazzara, and
portrayed by Emily Kinney. She is the daughter of veterinarian and farmer Hershel Greene and the younger half - sister of Maggie. The character has no specific
counterpart in the comic book series on which the show is based.
</item 46>

<item 47>
Pub
Traditional English ale was made solely from fermented malt. The practice of adding hops to produce beer was introduced from the Netherlands in the early 15th
century. Alehouses would each brew their own distinctive ale, but independent breweries began to appear in the late 17th century. By the end of the century
almost all beer was brewed by commercial breweries.
</item 47>

<item 48>
The Handmaid's Tale
The Handmaid's Tale is a 1985 dystopian novel by Canadian author Margaret Atwood. Set in a near - future New England, in a totalitarian, Christian theonomy that
has overthrown the United States government, the novel explores themes of women in subjugation and the various means by which they gain individualism and
independence. The novel's title echoes the component parts of Geoffrey Chaucer's The Canterbury Tales, which is a series of connected stories (``The Merchant's
Tale '',`` The Parson's Tale'', etc.).
</item 48>

<item 49>
Prohibition in the United States
On October 28, 1919, Congress passed the Volstead Act, the popular name for the National Prohibition Act, over President Woodrow Wilson's veto. The act
established the legal definition of intoxicating liquors as well as penalties for producing them. Although the Volstead Act prohibited the sale of alcohol, the
federal government lacked resources to enforce it.
</item 49>

<item 50>
History of the Puritans in North America
By contrast, nearly half of the Puritan immigrants to the New World were women, and there was very little intermarriage with Indians. The majority of families
who traveled to Massachusetts Bay were families in progress, with parents who were not yet through with their reproductive years and whose continued fertility
made New England's population growth possible. The women who emigrated were critical agents in the success of the establishment and maintenance of the Puritan
colonies in North America. Success in the early colonial economy depended largely on labor, which was conducted by members of Puritan families.
</item 50>

<item 51>
Alcohol law
Alcohol laws are laws in relation to the manufacture, use, influence and sale of alcohol (also known formally as ethanol) or alcoholic beverages that contains
ethanol. The United States defines an alcoholic beverage as, ``any beverage in liquid form which contains not less than one - half of one percent of alcohol by
volume '', but this definition varies internationally. These laws can restrict those who can produce alcohol, those who can buy it, where one can buy it, or
even prohibit the use and sale of alcohol entirel
</item 51>

<item 52>
Alcohol laws of New York
In response to the National Minimum Drinking Age Act in 1984, which reduced by up to 10% the federal highway funding of any state which did not have a minimum
purchasing age of 21, the New York Legislature raised the drinking age from 19 to 21, effective December 1, 1985. (The drinking age had been 18 for many years
before the first raise in 1982, to 19.) Persons under 21 are prohibited from purchasing alcohol or possessing alcohol with the intent to consume, unless the
alcohol was given to that person by their parent or legal guardian. There is no law prohibiting where people under 21 may possess or consume alcohol that was
given to them by their parents. Persons under 21 are prohibited from having a blood alcohol level of 0.02% or higher while driving.
</item 52>

<item 53>
The Handmaid's Tale (TV series)
The Handmaid's Tale is an American television series created by Bruce Miller based on the 1985 novel of the same name by Canadian writer Margaret Atwood. It was
ordered by streaming service Hulu with a straight - to - series order of 10 episodes, with the production beginning in late 2016.
</item 53>

<item 54>
Prohibition in the United States
Prohibition in the United States was a nationwide constitutional ban on the production, importation, transportation, and sale of alcoholic beverages from 1920
to 1933.
</item 54>

<item 55>
Cotton
Successful cultivation of cotton requires a long frost-free period, plenty of sunshine, and a moderate rainfall, usually from 600 to 1,200 mm (24 to 47 in).
Soils usually need to be fairly heavy, although the level of nutrients does not need to be exceptional. In general, these conditions are met within the
seasonally dry tropics and subtropics in the Northern and Southern hemispheres, but a large proportion of the cotton grown today is cultivated in areas with
less rainfall that obtain the water from irrigation. Production of the crop for a given year usually starts soon after harvesting the preceding autumn. Cotton
is naturally a perennial but is grown as an annual to help control pests. Planting time in spring in the Northern hemisphere varies from the beginning of
February to the beginning of June. The area of the United States known as the South Plains is the largest contiguous cotton-growing region in the world. While
dryland (non-irrigated) cotton is successfully grown in this region, consistent yields are only produced with heavy reliance on irrigation water drawn from the
Ogallala Aquifer.
</item 55>

<item 56>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale. She was nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series for the latter role.
</item 56>

<item 57>
Grey's Anatomy (season 13)
The thirteenth season of the American television medical drama Grey's Anatomy premiered on September 22, 2016, in the United States on the American Broadcasting
Company (ABC), and consisted of 24 episodes. The season was ordered on March 3, 2016, along with ABC's other shows. The season is produced by ABC Studios, in
association with ShondaLand Production Company and The Mark Gordon Company; the showrunner being Shonda Rhimes.
</item 57>

<item 58>
The Choice (2016 film)
Principal photography on the film began on October 13, 2014, in Wilmington, North Carolina, and lasted through November 21. For the first three days, the crew
and extras filmed at the Dockside Restaurant & Bar and Bridge Tender Marina along with actors, near Wrightsville Beach. On October 20, filming was taking place
at Hanover Seaside Club in Wrightsville Beach. The production later moved to downtown Wilmington, where filming took place in a house.
</item 58>

<item 59>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 59>

<item 60>
2018 Major League Baseball season
The 2018 Major League Baseball season began on March 29, 2018, and is scheduled to end on September 30. The Postseason will begin on October 2. The 2018 World
Series is set to begin on October 23, and a potential Game 7 is scheduled on October 31.
</item 60>

<item 61>
Pub
The number of pubs in the UK has declined year on year, at least since 1982. Various reasons are put forward for this, such as the failure of some
establishments to keep up with customer requirements. Others claim the smoking ban of 2007, intense competition from gastro-pubs, the availability of cheap
alcohol in supermarkets or the general economic climate are either to blame, or are factors in the decline. Changes in demographics may be an additional factor.
</item 61>

<item 62>
The Secret Daughter
The Secret Daughter is an Australian television drama series which premiered on the Seven Network on 3 October 2016. The series is written by Justin Monjo, Greg
Haddrick, Louise Bowes and Keith Thompson and directed by Leah Purcell, Geoff Bennett and Paul Moloney. The drama centres around part - time country pub singer
Billie Carter (Jessica Mauboy), who has a chance meeting with a wealthy city hotelier and rediscovers information about her family and history. The second
season premiered on 8 November 2017.
</item 62>

<item 63>
Mary, mother of Jesus
Mary's special position within God's purpose of salvation as "God-bearer" (Theotokos) is recognised in a number of ways by some Anglican Christians. All the
member churches of the Anglican Communion affirm in the historic creeds that Jesus was born of the Virgin Mary, and celebrates the feast days of the
Presentation of Christ in the Temple. This feast is called in older prayer books the Purification of the Blessed Virgin Mary on February 2. The Annunciation of
our Lord to the Blessed Virgin on March 25 was from before the time of Bede until the 18th century New Year's Day in England. The Annunciation is called the
"Annunciation of our Lady" in the 1662 Book of Common Prayer. Anglicans also celebrate in the Visitation of the Blessed Virgin on 31 May, though in some
provinces the traditional date of July 2 is kept. The feast of the St. Mary the Virgin is observed on the traditional day of the Assumption, August 15. The
Nativity of the Blessed Virgin is kept on September 8.
</item 63>

<item 64>
Meditations in an Emergency
In the season's first episode, ``For Those Who Think Young, ''the book is read by an unknown character in a bar and later by the show's main character, Don
Draper. At the conclusion of the episode, a passage from the fourth section of the poem`` Mayakovsky'' is read as Draper inscribes the book to a then - unknown
recipient with the message, ``Made me think of you - D '', and subsequently places the book in an envelope and drops it in the mailbox. In the season's 12th
episode,`` The Mountain King'', Draper, visiting California on business, visits Anna Draper and finds the book he sent on her bookshelf -- revealing that she
was the previously unknown recipient. Episode 13, ``Meditations in an Emergency '', is set at the time of the Cuban Missile Crisis and takes its title directly
from O'Hara's book.
</item 64>

<item 65>
Alcohol laws of Kansas
In response to the National Minimum Drinking Age Act in 1984, which reduced by 10% the federal highway funding of any state which did not have a minimum
drinking age of 21, the Kansas Legislature raised the drinking age from 18 to 21, effective January 1, 1985. Previously, the drinking age for CMB was 18.
Persons under 21 are prohibited from purchasing or possessing any type of alcohol, from consuming alcohol for anything other than religious or prescribed
medicinal purposes, or from having a blood alcohol level of more than. 02%. There is exception for parents wishing to provide their own child CMB under K.S.A.
41 - 727 (e).
</item 65>

<item 66>
Eritrea
In an attempt at reform, Eritrean government officials and NGO representatives have participated in numerous public meetings and dialogues. In these sessions
they have answered questions as fundamental as, "What are human rights?", "Who determines what are human rights?", and "What should take precedence, human or
communal rights?" In 2007, the Eritrean government also banned female genital mutilation. In Regional Assemblies and religious circles, Eritreans themselves
speak out continuously against the use of female circumcision. They cite health concerns and individual freedom as being of primary concern when they say this.
Furthermore, they implore rural peoples to cast away this ancient cultural practice. Additionally, a new movement called Citizens for Democratic Rights in
Eritrea aimed at bringing about dialogue between the government and opposition was formed in early 2009. The group consists of ordinary citizens and some people
close to the government.
</item 66>

<item 67>
Eritrea
According to recent estimates, 50% of the population adheres to Christianity, Islam 48%, while 2% of the population follows other religions including
traditional African religion and animism. According to a study made by Pew Research Center, 63% adheres to Christianity and 36% adheres to Islam. Since May
2002, the government of Eritrea has officially recognized the Eritrean Orthodox Tewahedo Church (Oriental Orthodox), Sunni Islam, the Eritrean Catholic Church
(a Metropolitanate sui juris) and the Evangelical Lutheran church. All other faiths and denominations are required to undergo a registration process. Among
other things, the government's registration system requires religious groups to submit personal information on their membership to be allowed to worship.
</item 67>

<item 68>
Atalia
The original Athaliah was a Biblical queen of Judea, whom the Bible presents as a tyrannical usurper and idolater. Used, though not commonly, as a female first
name in Israel, Atalia is a secularist name associated with the sector of Israeli society which tends to rebel against old traditions and conventions and seek
new ways. This meaning is obvious to Israeli audiences, and clearly has some relevance to the film's themes.
</item 68>

<item 69>
State of Goshen
Located in Tswana territory west of the Transvaal, Goshen existed as an independent nation for a short period; from 1882 to 1883 as the State of Goshen and,
after unification with neighbouring Stellaland, as the United States of Stellaland (Dutch: "Verenigde Staten van Stellaland") from 1883 to 1885.
</item 69>

<item 70>
Daylight saving time in the United States
Daylight saving time starts on the second Sunday in March and ends on the first Sunday in November, with the time changes taking place at 2: 00 a.m. local time.
With a mnemonic word play referring to seasons, clocks ``spring forward, fall back ''-- that is, in springtime the clocks are moved forward from 2: 00 a.m. to
3: 00 a.m. and in fall they are moved back from 2: 00 a.m. to 1: 00 a.m. Daylight saving time lasts for a total of 34 weeks (238 days) every year, about 65% of
the entire year.
</item 70>

<item 71>
Opening Day
Major League Baseball had most of its teams open the 2011 season on a Thursday (March 31) or Friday (April 1) rather than the traditional Monday, in order to
prevent the World Series from extending into November. Similarly, most teams opened the 2012 season on Thursday (April 5) or Friday (April 6). However,
subsequent seasons through 2017 returned to Monday openers for most teams. For the 2018 season, all 30 teams were scheduled to open the season on Thursday,
March 29 (the earliest domestic start for a regular season in MLB history, and the first time since 1968 that all major league teams were scheduled to start the
season on the same day, although two games were subsequently rained out and postponed to Friday, March 30).
</item 71>

<item 72>
Home (Robinson novel)
Home is a novel written by the Pulitzer Prize-winning American author Marilynne Robinson. Published in 2008, it is Robinson's third novel, preceded by
"Housekeeping" in 1980 and "Gilead" in 2004.
</item 72>

<item 73>
General Hospital
General Hospital (commonly abbreviated GH) is an American daytime television medical drama. It is listed in Guinness World Records as the longest - running
American soap opera in production and the second longest - running drama in television in American history after Guiding Light. Concurrently, it is the world's
third longest - running scripted drama series in production after British serials The Archers and Coronation Street, as well as the world's second - longest -
running televised soap opera still in production. General Hospital premiered on the ABC television network on April 1, 1963. Same - day broadcasts as well as
classic episodes were aired on SOAPnet from January 20, 2000, to December 31, 2013, following Disney - ABC's decision to discontinue the network. General
Hospital is the longest - running serial produced in Hollywood, and the longest - running entertainment program in ABC television history. It holds the record
for most Daytime Emmy Awards for Outstanding Drama Series, with 13 wins.
</item 73>

<item 74>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 74>

<item 75>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood. The book was originally published in 1985. Set in a near - future New England, in a
totalitarian, Christian theonomy that has overthrown the United States government. The novel is based around the journey of the handmaid Offred, an emphasis on
the possessive form ``of Fred, ''as handmaids are forbidden to use their birth names and must echo the male, or master, for whom they serve.
</item 75>

<item 76>
Practical Magic
Caralyn Kozlowski as Regina, Sally and Gillian's mother, who died of a broken heart after losing her husband to the Owens' curse.
</item 76>

<item 77>
The Handmaid's Tale (TV series)
The Handmaid's Tale is an American web television series created by Bruce Miller, based on the 1985 novel of the same name by Margaret Atwood. It was ordered by
streaming service Hulu with a straight - to - series order of 10 episodes, with the production beginning in late 2016. The plot follows a dystopian future
following a Second American Civil War where women, called ``Handmaids '', are forced into sexual and child - bearing servitude.
</item 77>

<item 78>
Alcohol laws of Maine
Alcohol may be sold between the hours of 5am and 1am each day of the week. On New Year's Day, alcohol may be sold until 2 a.m.
</item 78>

<item 79>
Literature of East Germany
East German literature is the literature produced in East Germany from the time of the Soviet occupation in 1945 until the end of the communist government in
1990. The literature of this period was heavily influenced by the concepts of socialist realism and controlled by the communist government. As a result, the
literature of the German Democratic Republic (East Germany) was for decades dismissed as nothing more than "Boy meet Tractor literature", but its study is now
considered a legitimate field. Because of its language, the literature is more accessible to western scholars and is considered to be one of the most reliable,
if not the most reliable, sources about East Germany.
</item 79>

<item 80>
Gleason, Tennessee
Gleason is a town in Weakley County, Tennessee, United States. The population was 1,375 at the 2017 census. The city also holds the annual Tater Town Parade and
festival in the fall, and the Hometown Christmas event in the winter. The Ladies High School basketball team, the Lady Bulldogs, has won the State Championship
on three separate occasions, in 1992, 1999 and 2007.
</item 80>

<item 81>
Gera (woreda)
Gera is one of the woredas in the Oromia Region of Ethiopia. It is named after the former Kingdom of Gera, whose territory was approximately the same as the
modern woreda. Part of the Jimma Zone, Gera is bordered on the south by the Gojeb River which separates it from the Southern Nations, Nationalities and Peoples
Region, on the northwest by Sigmo, on the north by Setema, on the northeast by Gomma, and on the east by Seka Chekorsa. The administrative center of this woreda
is Chira; other towns in Gera include Cheriko and Dusta.
</item 81>

<item 82>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 82>

<item 83>
The Handmaid's Tale
The Handmaid's Tale is a dystopian novel by Canadian author Margaret Atwood, originally published in 1985. It is set in a near - future New England, in a
totalitarian state resembling a theonomy, which has overthrown the United States government. The novel focuses on the journey of the handmaid Offred. Her name
derives from the possessive form ``of Fred ''; handmaids are forbidden to use their birth names and must echo the male, or master, whom they serve.
</item 83>

<item 84>
Sarah Osborne
All three women were considered social outcasts, albeit for different reasons. Tituba was an enslaved woman for Samuel Parris and his family; she and Sarah Good
were both poor women, whereas Osborne was not. Osborne had not attended church in almost three years due to a long illness, and was still dealing with legal
issues with the Putnam family. The accusations against Osborne likely were the product of powerful suggestions from the Putnam family. The warrant for Sarah
Osborne's arrest was written for March 1, 1692. She was to be placed in the Boston jails for the duration of her examinations and trials and was sent to Boston
along with Tituba and Sarah Good on March 7th, 1692. During her examinations, she claimed she was innocent and denied being involved with evil spirits or
hurting the children. She did not confess, nor did she accuse anyone else. This contrasts Tituba's account, who confessed to witchcraft and claimed that Osborne
and Sarah Good participated in witchcraft with her. Osborne died in jail on May 10, 1692, believed to have been 49 years of age.
</item 84>

<item 85>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 85>

<item 86>
Adaba (woreda)
Adaba is one of the woredas in the Oromia Region of Ethiopia; it shares the name of its administrative center, Adaba. Part of the West Arsi Zone, Adaba is
bordered on the southwest by Nensebo, on the west by Dodola, on the northwest by the Shabelle River which separates it from the Gedeb Asasa, and on the east and
south by Bale Zone.
</item 86>

<item 87>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White Oak Pictures MGM Television Hulu Originals Release
Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 87>

<item 88>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 88>

<item 89>
British Summer Time
BST begins at 01: 00 GMT on the last Sunday of March and ends at 01: 00 GMT (02: 00 BST) on the last Sunday of October. Since 22 October 1995, the starting and
finishing times of daylight saving time across the European Union have been aligned -- for instance Central European Summer Time begins and ends on the same
Sundays at exactly the same time (that is, 02: 00 CET, which is 01: 00 GMT). Between 1972 and 1995, BST began and ended at 02: 00 GMT on the third Sunday in
March (or second Sunday when Easter fell on the third) and fourth Sunday in October.
</item 89>

<item 90>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 90>

<item 91>
The Handmaid's Tale
The Handmaid's Tale is set in the Republic of Gilead, a theonomic military dictatorship formed within the borders of what was formerly the United States of
America.
</item 91>

<item 92>
WGGG
WGGG is a commercial radio station in Gainesville, Florida, broadcasting to the Gainesville-Ocala, Florida area on 1230 AM. WGGG is the NBC Sports Radio
affiliate for Gainesville; additionally, it broadcasts local content provided by Ocala station WMOP, owned by the same company and co-marketed together with
WGGG as "Florida Sports Talk".
</item 92>

<item 93>
Legal drinking age
Mexico 18 The minimum age to buy and consume alcoholic beverages is regulated by each state of Mexico. But all states have set a minimum age of 18 years, and in
no state it is illegal for minors to buy and consume alcohol.
</item 93>

<item 94>
The Dukes of Hazzard
Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry
firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission
from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they
would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time
limit. Several other technicalities of their probation also came into play at various times.
</item 94>

<item 95>
List of Downton Abbey episodes
Downton Abbey is a British period drama television series created by Julian Fellowes and co-produced by Carnival Films and Masterpiece. It first aired on ITV in
the United Kingdom on 26 September 2010, and on PBS in the United States on 9 January 2011, as part of the Masterpiece Classic anthology. Six series have been
made, the sixth airing in the autumn of 2015 in the UK and Ireland, and in January 2016 in the United States. On 26 March 2015, the sixth series was confirmed
to be the final series, with the final episode airing in the UK on 25 December 2015 on ITV. During the course of the programme, 52 episodes of Downton Abbey
aired over six series.
</item 95>

<item 96>
History of the United States
The American Revolutionary War began at Concord and Lexington in April 1775 when the British tried to seize ammunition supplies and arrest the Patriot leaders.
</item 96>

<item 97>
Pharmaceutical industry
Prior to the second world war, birth control was prohibited in many countries, and in the United States even the discussion of contraceptive methods sometimes
led to prosecution under Comstock laws. The history of the development of oral contraceptives is thus closely tied to the birth control movement and the efforts
of activists Margaret Sanger, Mary Dennett, and Emma Goldman. Based on fundamental research performed by Gregory Pincus and synthetic methods for progesterone
developed by Carl Djerassi at Syntex and by Frank Colton at G.D. Searle & Co., the first oral contraceptive, Enovid, was developed by E.D. Searle and Co. and
approved by the FDA in 1960. The original formulation incorporated vastly excessive doses of hormones, and caused severe side effects. Nonetheless, by 1962, 1.2
million American women were on the pill, and by 1965 the number had increased to 6.5 million. The availability of a convenient form of temporary contraceptive
led to dramatic changes in social mores including expanding the range of lifestyle options available to women, reducing the reliance of women on men for
contraceptive practice, encouraging the delay of marriage, and increasing pre-marital co-habitation.
</item 97>

<item 98>
Normal (New Girl)
Fox subsequently released a set of official rules for the game, which can be summarized ``There are no real rules ''. The characters also played True American
in`` Cooler'', the 15th episode of the second season, in ``Mars Landing '', the 20th episode of the third season and in`` Wedding Eve'' the 21st episode of the
fifth season.
</item 98>

<item 99>
Legal drinking age
The minimum age to purchase and consume varies, but the most common age is 18 years. However, in North America the age limits varies between 18 and 21 years of
age. Throughout the United States the minimum legal age to purchase any alcoholic beverage from a shop, supermarket, liquor store, bar, club or any other
licensed premises is 21 years of age. In Canada each province can decide which minimum age limit is to be set to buy or consume alcohol. Most provinces have a
minimum age of 19 years, while Alberta, Manitoba and Quebec have set a minimum age of 18 years. In South America all countries have set a minimum purchase age
of 18 years, except for Guyana where minors aged 16 or 17 may consume a glass of beer, wine or cider in a restaurant provided they buy a meal, and Paraguay the
only country with a minimum legal purchase and drinking age of 20 years.
</item 99>

<item 100>
Samira Wiley
Samira Wiley (born April 15, 1987) is an American actress and model. She is best known for playing Poussey Washington in the Netflix series Orange Is the New
Black and for playing Moira in the Hulu series The Handmaid's Tale, for which she was nominated for the Primetime Emmy Award for Outstanding Supporting Actress
in a Drama Series.
</item 100>
=== END ITEM id=6699689bd08c921f ===
