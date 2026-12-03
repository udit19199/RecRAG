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

=== ITEM id=334d7aa7b592d4a4 ===
Gold sentences and facts:
Sentence 0: Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado that is home to the Colorado Rapids men's professional soccer team. The stadium seats up to 18,061 people for soccer matches, but can accommodate up to 19,734 for special soccer events and 27,000 for concerts. It became the third home venue for the Rapids upon its opening in 2007. Sitting at just over 5,200 feet above sea level, the stadium has the highest elevation of any stadium regularly used by MLS teams.
  Fact 0.0: Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado.
  Fact 0.1: Dick's Sporting Goods Park is home to the Colorado Rapids men's professional soccer team.
  Fact 0.2: Dick's Sporting Goods Park seats up to 18,061 people for soccer matches.
  Fact 0.3: Dick's Sporting Goods Park can accommodate up to 19,734 people for special soccer events.
  Fact 0.4: Dick's Sporting Goods Park can accommodate up to 27,000 people for concerts.
  Fact 0.5: Dick's Sporting Goods Park became the third home venue for the Rapids upon its opening in 2007.
  Fact 0.6: Dick's Sporting Goods Park sits at just over 5,200 feet above sea level.
  Fact 0.7: Dick's Sporting Goods Park has the highest elevation of any stadium regularly used by MLS teams.
Sentence 1: The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer (MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
  Fact 1.0: The Colorado Rapids are an American professional soccer club.
  Fact 1.1: The Colorado Rapids are based in the Denver suburb of Commerce City, Colorado.
  Fact 1.2: The Colorado Rapids compete in Major League Soccer (MLS).
  Fact 1.3: The Colorado Rapids are a member of the Western Conference.
  Fact 1.4: The Colorado Rapids franchise began play in 1996.
  Fact 1.5: The Colorado Rapids franchise was one of the charter clubs in MLS.

Retrieved items:
<item 1>
Montreal Impact
The Montreal Impact () is a Canadian professional soccer team based in Montreal, Quebec. The Impact competes as a member of the Eastern Conference in Major
League Soccer (MLS). The team began play in 2012 as an expansion team of the league, being the league's third Canadian club, and replaced the North American
Soccer League team of the same name.
</item 1>

<item 2>
Major professional sports leagues in the United States and Canada
League Teams Recent Average Attendance 2009 Avg. Attendance% Change since 2009 Games per team per year Ref National Football League 32 7004673960000000000 ♠
67,396 (2017) 65,043 + 4% 16 Major League Baseball 30 7004300420000000000 ♠ 30,042 (2017) 30,300 − 1% 162 Canadian Football League 9 7004246440000000000 ♠
24,644 (2017) 28,054 -- 12% 18 Major League Soccer 22 7004221120000000000 ♠ 22,112 (2017) 16,037 + 38% 34 National Basketball Association 30 7004178840000000000
♠ 17,884 (2017) 17,520 + 2% 82 National Hockey League 31 7004174220000000000 ♠ 17,422 (2017) 17,460 0% 82
</item 2>

<item 3>
San Jose Earthquakes
The San Jose Earthquakes are an American professional soccer team based in San Jose, California, United States, that competes as a member of the Western
Conference of Major League Soccer (MLS). The franchise began play in 1996 (originally as the San Jose Clash) as one of the charter clubs of the league. The
Earthquakes took part in the first game in MLS history, defeating D.C. United 1–0. The Earthquakes have won two MLS Cup titles, in 2001 and 2003, and two
Supporters' Shields in 2005 and 2012. In 2002, the team played in its first CONCACAF Champions Cup (now called the CONCACAF Champions League), making it to the
quarterfinals.
</item 3>

<item 4>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 4>

<item 5>
Colorado Rapids
The Colorado Rapids are an American professional soccer club based in the Denver suburb of Commerce City, Colorado. The Rapids compete in Major League Soccer
(MLS) as a member of the Western Conference. The franchise began play in 1996 as one of the charter clubs in MLS.
</item 5>

<item 6>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 6>

<item 7>
Dick's Sporting Goods Park
Dick's Sporting Goods Park, also known as DSG Park, is a soccer-specific stadium located in Commerce City, Colorado that is home to the Colorado Rapids men's
professional soccer team. The stadium seats up to 18,061 people for soccer matches, but can accommodate up to 19,734 for special soccer events and 27,000 for
concerts. It became the third home venue for the Rapids upon its opening in 2007. Sitting at just over 5,200 feet above sea level, the stadium has the highest
elevation of any stadium regularly used by MLS teams.
</item 7>

<item 8>
Washington Nationals
The Washington Nationals are a professional baseball team based in Washington, D.C.. The Nationals compete in Major League Baseball (MLB) as a member club of
the National League (NL) East division. From 2005 to 2007, the team played in RFK Stadium; since 2008 their home stadium has been Nationals Park on South
Capitol Street in Southeast D.C., near the Anacostia River.
</item 8>

<item 9>
Isotopes Park
Isotopes Park is a minor league baseball stadium located in Albuquerque, New Mexico and is the home field of the Albuquerque Isotopes of the Pacific Coast
League, the Triple-A affiliate of the Colorado Rockies. The facility was also previously used by the baseball program of the University of New Mexico. The
stadium also hosts New Mexico United, an expansion team in the United Soccer League that began play in 2019.
</item 9>

<item 10>
Richmond, Virginia
Richmond is not home to any major league professional sports teams, but since 2013, the Washington Redskins of the National Football League have held their
summer training camp in the city. There are also several minor league sports in the city, including the Richmond Kickers of the USL Professional Division (third
tier of American soccer) and the Richmond Flying Squirrels of the Class AA Eastern League of Minor League Baseball (an affiliate of the San Francisco Giants).
The Kickers began playing in Richmond in 1993, and currently play at City Stadium. The Squirrels opened their first season at The Diamond on April 15, 2010.
From 1966 through 2008, the city was home to the Richmond Braves, a AAA affiliate of the Atlanta Braves of Major League Baseball, until the franchise relocated
to Georgia.
</item 10>
=== END ITEM id=334d7aa7b592d4a4 ===
