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

=== ITEM id=00e33eec98755e75 ===
Gold sentences and facts:
Sentence 0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 0.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 0.1: The Republicans had not controlled the Senate since January 2007.
  Fact 0.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 0.3: The Republicans held all of their seats.
  Fact 0.4: The Republicans gained nine Democratic-held seats.
  Fact 0.5: Republicans defeated five Democratic incumbents.
Sentence 1: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 1.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government.
  Fact 1.1: The One Hundred Fourteenth United States Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 1.2: The One Hundred Fourteenth United States Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 1.3: The One Hundred Fourteenth United States Congress met during the final two full years of Barack Obama's presidency.
  Fact 1.4: The 2014 elections gave the Republicans control of the Senate.
  Fact 1.5: The 2014 elections gave the Republicans control of both houses of Congress.
  Fact 1.6: The Republicans had control of the Senate for the first time since the 109th Congress.
  Fact 1.7: The One Hundred Fourteenth Congress began with 248 seats in the House of Representatives.
  Fact 1.8: The One Hundred Fourteenth Congress began with 54 seats in the Senate.
  Fact 1.9: The One Hundred Fourteenth Congress began with the largest Republican majority since the 71st Congress of 1929–1931.
Sentence 2: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 2.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate.
  Fact 2.1: The Standing Rules of the Senate govern the Senate's procedure.
  Fact 2.2: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 2.3: The Constitution states: 'Each House may determine the rules of its proceedings...'

Retrieved items:
<item 1>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 1>

<item 2>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 2>

<item 3>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 3>

<item 4>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 4>

<item 5>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 5>

<item 6>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 6>

<item 7>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 7>

<item 8>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 8>

<item 9>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 9>

<item 10>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 10>
=== END ITEM id=00e33eec98755e75 ===

=== ITEM id=0ba8deab0ece3af7 ===
Gold sentences and facts:
Sentence 0: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 0.0: Quinn was born in Green Bay, Wisconsin.
  Fact 0.1: Quinn was a realtor.
  Fact 0.2: Quinn served on the Green Bay Common Council from 1955 until 1973.
  Fact 0.3: Quinn served on the Brown County, Wisconsin Board of Supervisors from 1955 until 1973.
  Fact 0.4: Quinn served on the local Board of Education from 1955 until 1973.
  Fact 0.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 0.6: Quinn was a Republican.
Sentence 1: Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of Historic Places in 1974.
  Fact 1.0: Main Hall is an academic building.
  Fact 1.1: Main Hall is on the campus of Lawrence University.
  Fact 1.2: Lawrence University is in Appleton, Wisconsin.
  Fact 1.3: Main Hall was constructed in 1853.
  Fact 1.4: Main Hall was listed on the National Register of Historic Places in 1974.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school.
  Fact 2.1: Pulaski High School is in Pulaski, Wisconsin.
  Fact 2.2: Pulaski High School is in Brown County, Wisconsin.
  Fact 2.3: Pulaski High School's school district also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.4: Pulaski High School serves students in grades 9 through 12.
  Fact 2.5: Pulaski High School's mascot is the Red Raider.
Sentence 3: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 3.0: John C. Petersen was born on November 2, 1842.
  Fact 3.1: John C. Petersen died on July 10, 1887.
  Fact 3.2: John C. Petersen was an American butcher.
  Fact 3.3: John C. Petersen was an American farmer.
  Fact 3.4: John C. Petersen was from Appleton, Wisconsin.
  Fact 3.5: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 3.6: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 3.7: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 3.8: John C. Petersen was opposed by a Democrat in the re-election.

Retrieved items:
<item 1>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 1>

<item 2>
Minnesota State Capitol
The Minnesota State Capitol is the seat of government for the U.S. state of Minnesota, in its capital city of Saint Paul. It houses the Minnesota Senate,
Minnesota House of Representatives, the office of the Attorney General and the office of the Governor. The building also includes a chamber for the Minnesota
Supreme Court, although court activities usually take place in the neighboring Minnesota Judicial Center.
</item 2>

<item 3>
Area codes 715 and 534
North American telephone area codes 715 and 534 are state of Wisconsin area codes covering most of the northern part of the state.
</item 3>

<item 4>
Patch Grove, Wisconsin
Patch Grove is a village in Grant County, Wisconsin, United States. The population was 198 at the 2010 census. The village is located within the Town of Patch
Grove.
</item 4>

<item 5>
Main Hall (Lawrence University)
Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of
Historic Places in 1974.
</item 5>

<item 6>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 6>

<item 7>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 7>

<item 8>
Nepeuskun, Wisconsin
Nepeuskun, sometimes called Nepeuskin is a town in Winnebago County, Wisconsin, United States. The population was 710 at the 2010 census. The unincorporated
communities of Koro and Rush Lake are located in the town.
</item 8>

<item 9>
Hill, Wisconsin
Hill is a town in Price County, Wisconsin, United States. The population was 364 at the 2000 census. Timms Hill, the highest point in Wisconsin, is located in
the town of Hill.
</item 9>

<item 10>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 10>
=== END ITEM id=0ba8deab0ece3af7 ===
