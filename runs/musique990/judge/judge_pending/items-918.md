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

=== ITEM id=ba9213514d9fbdec ===
Gold sentences and facts:
Sentence 0: "Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con Lola".
  Fact 0.0: 'Desde El Principio' was the duo's final album for the Sony Music Entertainment label.
  Fact 0.1: The duo was signed to the Sony Music Entertainment label for some fifteen years.
  Fact 0.2: The label went through a series of mergers in various forms.
  Fact 0.3: The label was once named CBS Records Spain.
  Fact 0.4: The label was once named Epic Records Spain.
  Fact 0.5: The label was once named CBS-Epic Spain.
  Fact 0.6: The label eventually became a sublabel to Sony Music Spain.
  Fact 0.7: Today the label is a subsidiary to the multinational Sony BMG Music Entertainment conglomerate.
  Fact 0.8: In 2006 Azúcar Moreno returned to their previous label EMI Music.
  Fact 0.9: Azúcar Moreno returned to EMI Music for the album 'Bailando Con Lola'.
Sentence 1: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 1.0: Sony Music Entertainment Inc. (sometimes known as Sony Music or SME) is an American music corporation.
  Fact 1.1: Sony Music Entertainment is managed and operated by Sony Corporation of America (SCA).
  Fact 1.2: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 1.3: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 1.4: In 1938, American Record Corporation was renamed Columbia Recording Corporation, following ARC's acquisition by CBS.
  Fact 1.5: In 1966, the company was reorganized to become CBS Records.
  Fact 1.6: In 1987, Sony Corporation of Japan bought the company.
  Fact 1.7: In 1991, Sony renamed the company SME.
  Fact 1.8: Sony Music Entertainment is the world's second largest recorded music company, after Universal Music Group.
Sentence 2: Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail. Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.[citation needed]
  Fact 2.0: Santa Monica has a bike action plan.
  Fact 2.1: Santa Monica launched a Bicycle sharing system in November 2015.
  Fact 2.2: The city of Santa Monica is traversed by the Marvin Braude Bike Trail.
  Fact 2.3: Santa Monica received the Bicycle Friendly Community Award (Bronze in 2009).
  Fact 2.4: Santa Monica received the Bicycle Friendly Community Award (Silver in 2013).
  Fact 2.5: The Bicycle Friendly Community Award is given by the League of American Bicyclists.
  Fact 2.6: Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition.
  Fact 2.7: Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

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
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 2>

<item 3>
Small Factory
Small Factory was an American indie rock band formed in 1991 and based in Providence, R.I.. The group was well regarded as an exemplar of 1990s indie rock
although they never achieved great success or influence. The band broke up in 1995, and Dave Auchenbach formed Flora Street, while the other two members
continued working together as The Godrays. Phoebe Summersquash later voiced a character on the TV series Downtown, and in 2005 appeared in Sarah Silverman's
film "Jesus Is Magic." Alex Kemp moved to Chicago and formed the band Assassins with Joe Cassidy, Aaron Miller, Merritt Lear and David Golitko. After signing
with the major label Arista, the album was subsequently never released as the label's president L.A. Reid was fired and the holding company, BMG, briefly closed
the company.
</item 3>

<item 4>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 4>

<item 5>
New York City
The present mayor is Bill de Blasio, the first Democrat since 1993. He was elected in 2013 with over 73% of the vote, and assumed office on January 1, 2014.
</item 5>

<item 6>
Tucson, Arizona
Both the council members and the mayor serve four-year terms; none face term limits. Council members are nominated by their wards via a ward-level primary held
in September. The top vote-earners from each party then compete at-large for their ward's seat on the November ballot. In other words, on election day the whole
city votes on all the council races up for that year. Council elections are severed: Wards 1, 2, and 4 (as well as the mayor) are up for election in the same
year (most recently 2011), while Wards 3, 5, and 6 share another year (most recently 2013).
</item 6>

<item 7>
Country Music Association Award for Entertainer of the Year
Country Music Association Award for Entertainer of the Year Country United States Presented by Country Music Association First awarded 1967 Currently held by
Garth Brooks (2017)
</item 7>

<item 8>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 8>

<item 9>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 9>

<item 10>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 10>

<item 11>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 11>

<item 12>
Ford Greene
Aylsworth Crawford Greene III (born December 21, 1952) is an American attorney, political leader and former Mayor of San Anselmo, California. Greene is noted
for having successfully conducted litigation against the Church of Scientology and the Unification Church of the United States. Greene is a thrice-elected and
current San Anselmo town councilman. On December 14, 2010, he was voted unanimously by the council to the position of mayor and served in that capacity until
rotating out of the position in December 2011. In November, 2015 Greene won a third term on the council, which elected him that December to his second one-year
term as mayor.
</item 12>

<item 13>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 13>

<item 14>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 14>

<item 15>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 15>

<item 16>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 16>

<item 17>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 17>

<item 18>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 18>

<item 19>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 19>

<item 20>
Mexico City
The politics pursued by the administrations of heads of government in Mexico City since the second half of the 20th century have usually been more liberal than
those of the rest of the country, whether with the support of the federal government—as was the case with the approval of several comprehensive environmental
laws in the 1980s—or through laws recently approved by the Legislative Assembly. In April of the same year, the Legislative Assembly expanded provisions on
abortions, becoming the first federal entity to expand abortion in Mexico beyond cases of rape and economic reasons, to permit it regardless of the reason
should the mother request it before the twelfth week of pregnancy. In December 2009, the Federal District became the first city in Latin America, and one of
very few in the world, to legalize same-sex marriage.
</item 20>
=== END ITEM id=ba9213514d9fbdec ===

=== ITEM id=718e74ab01a87357 ===
Gold sentences and facts:
Sentence 0: Alaska regularly supports Republicans in presidential elections and has done so since statehood. Republicans have won the state's electoral college votes in all but one election that it has participated in (1964). No state has voted for a Democratic presidential candidate fewer times. Alaska was carried by Democratic nominee Lyndon B. Johnson during his landslide election in 1964, while the 1960 and 1968 elections were close. Since 1972, however, Republicans have carried the state by large margins. In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%. McCain's running mate was Sarah Palin, the state's governor and the first Alaskan on a major party ticket. Obama lost Alaska again in 2012, but he captured 40% of the state's vote in that election, making him the first Democrat to do so since 1968.
  Fact 0.0: Alaska regularly supports Republicans in presidential elections and has done so since statehood.
  Fact 0.1: Republicans have won Alaska's electoral college votes in all but one election that Alaska has participated in.
  Fact 0.2: The one election Republicans did not win Alaska's electoral college votes was 1964.
  Fact 0.3: No state has voted for a Democratic presidential candidate fewer times than Alaska.
  Fact 0.4: Alaska was carried by Democratic nominee Lyndon B. Johnson during his landslide election in 1964.
  Fact 0.5: The 1960 and 1968 elections were close in Alaska.
  Fact 0.6: Since 1972, Republicans have carried Alaska by large margins.
  Fact 0.7: In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%.
  Fact 0.8: McCain's running mate was Sarah Palin.
  Fact 0.9: Sarah Palin was the state's governor.
  Fact 0.10: Sarah Palin was the first Alaskan on a major party ticket.
  Fact 0.11: Obama lost Alaska again in 2012.
  Fact 0.12: Obama captured 40% of Alaska's vote in 2012.
  Fact 0.13: Obama was the first Democrat to capture 40% of Alaska's vote since 1968.
Sentence 1: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 1.0: The Republicans regained the majority of the Senate in the 114th Congress.
  Fact 1.1: The 114th Congress started in January 2015.
  Fact 1.2: The Republicans had not controlled the Senate since January 2007.
  Fact 1.3: The Republicans needed a net gain of at least six seats to obtain a Senate majority.
  Fact 1.4: The Republicans held all of their seats.
  Fact 1.5: The Republicans gained nine Democratic-held seats.
  Fact 1.6: The Republicans defeated five Democratic incumbents.
Sentence 2: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 2.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure.
  Fact 2.1: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 2.2: Article One, Section 5 of the United States Constitution states: "Each House may determine the rules of its proceedings... "

Retrieved items:
<item 1>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 1>

<item 2>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 2>

<item 3>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 3>

<item 4>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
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
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 6>

<item 7>
Alaska
Alaska regularly supports Republicans in presidential elections and has done so since statehood. Republicans have won the state's electoral college votes in all
but one election that it has participated in (1964). No state has voted for a Democratic presidential candidate fewer times. Alaska was carried by Democratic
nominee Lyndon B. Johnson during his landslide election in 1964, while the 1960 and 1968 elections were close. Since 1972, however, Republicans have carried the
state by large margins. In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%. McCain's running mate was Sarah Palin, the
state's governor and the first Alaskan on a major party ticket. Obama lost Alaska again in 2012, but he captured 40% of the state's vote in that election,
making him the first Democrat to do so since 1968.
</item 7>

<item 8>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 8>

<item 9>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 9>

<item 10>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 10>
=== END ITEM id=718e74ab01a87357 ===

=== ITEM id=0b939cfac04e6bd4 ===
Gold sentences and facts:
Sentence 0: Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and essays. Ph.D. in philology (1982).
  Fact 0.0: Victor L. Denisov (Victor Leonovich Denisov) was born on 17 January 1944 in Moscow, USSR.
  Fact 0.1: Victor L. Denisov is a Russian playwright.
  Fact 0.2: Victor L. Denisov is the author of 33 plays.
  Fact 0.3: Victor L. Denisov is known for depicting reality in forms and displays that are not typical to the Russian theater.
  Fact 0.4: Victor L. Denisov has been a member of the Moscow Writers Union since 1995.
  Fact 0.5: Victor L. Denisov is a member of the Theater Workers Union of the Russian Federation.
  Fact 0.6: Victor L. Denisov is a specialist in American 20th century drama.
  Fact 0.7: Victor L. Denisov is a translator of more than 20 plays from English.
  Fact 0.8: Victor L. Denisov is a translator of novels, novellas, short stories and essays from English.
  Fact 0.9: Victor L. Denisov holds a Ph.D. in philology, received in 1982.
Sentence 1: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 1.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 1.1: Truman dispatched the Seventh Fleet three months before the Chinese entered the war.
  Fact 1.2: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 1.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 1.4: China justified its entry into the war as a response to "American aggression in the guise of the UN".
Sentence 2: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 2.0: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 2.1: Lenin wrote extensively on the matter.
  Fact 2.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 2.3: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 2.4: Stalin's 'socialism in one country' created the model for subsequent inward looking Stalinist states.
  Fact 2.5: Stalin's 'socialism in one country' purged the early Internationalist elements.
  Fact 2.6: The internationalist tendencies of the early revolution were abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 2.7: In the late 1950s, in the after Stalin period called the "thaw", the new political leader Nikita Khrushchev put even more pressure on Soviet-American relations.
  Fact 2.8: Khrushchev started a new wave of anti-imperialist propaganda.
  Fact 2.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 2.10: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 2.11: Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
  Fact 2.12: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 2.13: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 2.14: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 2.15: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade.
  Fact 2.16: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 2.17: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.

Retrieved items:
<item 1>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 1>

<item 2>
Imperialism
During the First Sino-Japanese War in 1894, Japan absorbed Taiwan. As a result of the Russo-Japanese War in 1905, Japan took part of Sakhalin Island from
Russia. Korea was annexed in 1910. During World War I, Japan took German-leased territories in China’s Shandong Province, as well as the Mariana, Caroline, and
Marshall Islands. In 1918, Japan occupied parts of far eastern Russia and parts of eastern Siberia as a participant in the Siberian Intervention. In 1931 Japan
conquered Manchuria from China. During the Second Sino-Japanese War in 1937, Japan's military invaded central China and by the end of the Pacific War, Japan had
conquered much of the Far East, including Hong Kong, Vietnam, Cambodia, Myanmar, the Philippines, Indonesia, part of New Guinea and some islands of the Pacific
Ocean. Japan also invaded Thailand, pressuring the country into a Thai/Japanese alliance. Its colonial ambitions were ended by the victory of the United States
in the Second World War and the following treaties which remanded those territories to American administration or their original owners.
</item 2>

<item 3>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 3>

<item 4>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 4>

<item 5>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 5>

<item 6>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 6>

<item 7>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 7>

<item 8>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 8>

<item 9>
Victor Denisov
Victor L. Denisov (Victor Leonovich Denisov) (17 January 1944, Moscow, USSR) – a Russian playwright. The author of 33 plays. Known for depicting reality in
forms and displays that are not typical to the Russian theater. A member of the Moscow Writers Union (1995) and of the Theater Workers Union of the Russian
Federation. A specialist in American 20th century drama. A translator of more than 20 plays from English, as well as of novels, novellas, short stories and
essays. Ph.D. in philology (1982).
</item 9>

<item 10>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 10>

<item 11>
Russia and the American Revolution
The Russian Empire's role in the American Revolutionary War was part of a global conflict of colonial supremacy between the Thirteen Colonies and the Kingdom of
Great Britain. Prior to the onset of the war, the Russian Empire had already begun exploration along North America's west coast; and, the year following the
combat's conclusion, the Eurasian empire established its first colony in Alaska. Although the Russian Empire did not directly send troops or supplies to the
colonies or British Empire during the war, it responded to the Declaration of Independence, played a role in international diplomacy, and contributed to the
lasting legacy of the American Revolution abroad.
</item 11>

<item 12>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 12>

<item 13>
Imperialism
During the 20th century, historians John Gallagher (1919–1980) and Ronald Robinson (1920–1999) constructed a framework for understanding European imperialism.
They claim that European imperialism was influential, and Europeans rejected the notion that "imperialism" required formal, legal control by one government over
another country. "In their view, historians have been mesmerized by formal empire and maps of the world with regions colored red. The bulk of British
emigration, trade, and capital went to areas outside the formal British Empire. Key to their thinking is the idea of empire 'informally if possible and formally
if necessary.'"[attribution needed] Because of the resources made available by imperialism, the world's economy grew significantly and became much more
interconnected in the decades before World War I, making the many imperial powers rich and prosperous.
</item 13>

<item 14>
Communism in Korea
Alexandra Kim, a Korean who lived in Russia, is sometimes credited as the first Korean communist. She had joined the Bolsheviks in 1916. In 1917, Vladimir Lenin
sent her to Siberia to mobilize Koreans there against the counter-revolutionary forces and the Allied Expeditionary Forces. In Khabarovsk Kim was in charge of
external affairs at the Far - Eastern Department of the Party. There she met with Yi Dong - Wi, Kim Rip and other Korean independence fighters. Together they
founded the Korean People's Socialist Party, the first Korean communist party on June 28, 1918.
</item 14>

<item 15>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 15>

<item 16>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 16>

<item 17>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 17>

<item 18>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 18>

<item 19>
Imperialism
Cultural imperialism is when a country's influence is felt in social and cultural circles, i.e. its soft power, such that it changes the moral, cultural and
societal worldview of another. This is more than just "foreign" music, television or film becoming popular with young people, but that popular culture changing
their own expectations of life and their desire for their own country to become more like the foreign country depicted. For example, depictions of opulent
American lifestyles in the soap opera Dallas during the Cold War changed the expectations of Romanians; a more recent example is the influence of smuggled South
Korean drama series in North Korea. The importance of soft power is not lost on authoritarian regimes, fighting such influence with bans on foreign popular
culture, control of the internet and unauthorised satellite dishes etc. Nor is such a usage of culture recent, as part of Roman imperialism local elites would
be exposed to the benefits and luxuries of Roman culture and lifestyle, with the aim that they would then become willing participants.
</item 19>

<item 20>
Dwight D. Eisenhower
Eisenhower responded to the French defeat with the formation of the SEATO (Southeast Asia Treaty Organization) Alliance with the U.K., France, New Zealand and
Australia in defense of Vietnam against communism. At that time the French and Chinese reconvened Geneva peace talks; Eisenhower agreed the U.S. would
participate only as an observer. After France and the Communists agreed to a partition of Vietnam, Eisenhower rejected the agreement, offering military and
economic aid to southern Vietnam. Ambrose argues that Eisenhower, by not participating in the Geneva agreement, had kept the U.S out of Vietnam; nevertheless,
with the formation of SEATO, he had in the end put the U.S. back into the conflict.
</item 20>
=== END ITEM id=0b939cfac04e6bd4 ===
