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

This file has 4 items.

=== ITEM id=3833c99462e6d637 ===
Gold sentences and facts:
Sentence 0: Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.
  Fact 0.0: Terri Kathleen Nunn was born June 26, 1961.
  Fact 0.1: Terri Kathleen Nunn is an American singer.
  Fact 0.2: Terri Kathleen Nunn is an American actress.
Sentence 1: Sonya Scarlet (born 2 April 1980) is the singer and lyricist of the Italian extreme gothic metal band Theatres des Vampires.
  Fact 1.0: Sonya Scarlet was born 2 April 1980.
  Fact 1.1: Sonya Scarlet is the singer of the Italian extreme gothic metal band Theatres des Vampires.
  Fact 1.2: Sonya Scarlet is the lyricist of the Italian extreme gothic metal band Theatres des Vampires.

Retrieved items:
<item 1>
Moment of Truth (Terri Nunn album)
Moment of Truth is the début and sole solo album from American singer and actress Terri Nunn, best known as lead singer of the American New Wave/Synthpop band
Berlin.
</item 1>

<item 2>
Cherie Currie
Cherie Ann Currie (born November 30, 1959) is an American musician (instrumentalist, singer, songwriter), actress and artist.

 Currie was the lead vocalist of the Runaways, a rock band from Los Angeles, in the mid-to-late 1970s.

 After the Runaways, she became a solo artist.

 Then she teamed up with her identical twin sister, Marie Currie, and released an album with her.

 They released a duet "Since You Been Gone" which charted number 95 on US charts.

 Their band was called Cherie and Marie Currie.

 She is also well known for her role in the movie "Foxes".
</item 2>

<item 3>
Sonya Yoncheva
Sonya Yoncheva (Bulgarian: Соня Йончева, born 25 December 1981) is a Bulgarian operatic soprano.
</item 3>

<item 4>
Rita Fornia
Rita Fornia (17 July 1878 – 27 October 1922) was an American opera singer.

 She began her career in Europe at the beginning of the 20th century singing coloratura soprano roles.

 Early on in her career her voice darkened and dropped slightly causing her to focus more within the mezzo-soprano repertoire while still singing some soprano
roles.

 She joined the Metropolitan Opera company in 1907 where she performed regularly in mostly supporting roles until her retirement in 1922.

 She is best remembered today for portraying the role of the Abbess in the original production of Puccini's "Suor Angelica" in 1918.
</item 4>

<item 5>
Sarra Manning
Sarra Manning is a writer from England.

 She attended the University of Sussex and took up an English with Media Studies degree.

 She became a freelance writer after submitting her work to "Melody Maker".

 She worked as the entertainment editor for five years of the now-defunct teen magazine "J-17".

 Manning was the editor of "Elle Girl" (UK edition), then re-launched "What To Wear" magazine for the BBC and has worked on UK magazines such as "Bliss" and
"The Face".

 She's contributed to "ELLE", "Seventeen", "The Guardian" and "Details" and is a contributing editor to "ELLE UK" and writes regularly for "Grazia", "Red" and
"Stella", as well as consulting for a number of British magazine publishers.

 She has been dubbed the "teen queen extraordinaire" following the release of her hit teen fiction book "Guitar Girl", and the popular "Diary of a Crush"
trilogy.

 Her first adult novel, "Unsticky" was published by Headline in 2009.
</item 5>

<item 6>
Kim Tae-yeon discography
Kim Tae-yeon, better known by the mononym Taeyeon, is a South Korean singer.

 Her discography consists of one studio album, two extended plays (EPs), twenty singles (including four as featured artist), and three promotional singles.

 She debuted as a member of South Korean girl group Girls' Generation in August 2007 and initially gained some popularity as a singer upon recording soundtrack
songs "If" for "Hong Gil Dong" and "Can You Hear Me" for "Beethoven Virus" (2008).

 She subsequently established herself as one of the most renowned vocalist on the South Korean music scene with further soundtrack recordings, notably "I Love
You" for "" (2010), "Missing You like Crazy" for "The King 2 Hearts", "Closer" for "To the Beautiful You" (2012), and "And One" for "That Winter, the Wind
Blows" (2013), all of which managed to enter the top ten of South Korea's Gaon Digital Chart.
</item 6>

<item 7>
Kim Tae-yeon
Kim Tae-yeon (born March 9, 1989), referred to as Taeyeon, is a South Korean singer.

 She had been a trainee at S.M. Entertainment's Starlight Academy during her middle school years before debuting as a member of the agency's girl group, Girls'
Generation, in 2007.

 Since then, she has risen to prominence due to the group's success on the Asian music scene and further participated in the agency's projects Girls'
Generation-TTS and SM the Ballad.

 Aside from group activities, she has also recorded songs for various television dramas and movies.
</item 7>

<item 8>
Tara Elizabeth Conner (born 1985) is an American actress, model, advocate and beauty queen. Crowned Miss USA 2006, she also competed in Miss Teen USA and Miss
Universe and held several Kentucky pageant titles. She modeled on HDNet’s *Bikini Destinations* in 2004. Heather Burns (born 1975) is an American actress best
known as Miss Rhode Island in *Miss Congeniality* (2000); her films include
</item 8>

<item 9>
Rachel Willis-Sørensen
Rachel Willis-Sørensen (born 1984) is an American operatic soprano.

 She was a winner of the Metropolitan Opera National Council Auditions in 2010.

 In 2014, she won first prize, the Birgit Nilsson Prize, and the Zarzuela Prize of the Operalia competition.

 Other awards include first place in the 2009 Eleanor McCollum Competition for Young Singers in Houston and the 2010 Sara Tucker Grant from the Richard Tucker
Music Foundation.
</item 9>

<item 10>
Saffron (singer)
Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the
electronica band Republica.

 She also performed in London's "Starlight Express" for two years, appeared in the music video for the Chesney Hawkes hit, "The One and Only", and as a dancer
in the music video for N-Joi's single, "Mindflux".
</item 10>

<item 11>
Kim Tae-yeon (actress)
Kim Tae-yeon (born January 3, 1976) is a South Korean actress.

 She began her entertainment career as a model, winning Model Line's 40th Fashion Model contest in 1996 and the Pantene Model contest sponsored by Ford Models
in 2000.

 Kim made her film debut in the highly controversial film "Lies" in 1999.
</item 11>

<item 12>
Norine Burgess
Norine Burgess is a Canadian singer.

 She is a graduate of the University of Calgary and the University of Toronto’s Opera School, mezzo-soprano.

 She received additional training as a member of the Canadian Opera Company (COC) Ensemble where she appeared in Electra, Suor Angelica, Lulu and Der
Rosenkavalier.

 Ms. Burgess also performed Le Nozze di Figaro(Cherubino), Ariadne auf Naxos (Dryad), La Traviata(Flora) and Die Zauberflöte (Second Lady) with the COC.

 Additional operatic successes include Le Nozze di Figaro (Cherubino) and Carmen (Mercedes) with the Vancouver Opera, Fenena in Nabucco with Manitoba Opera,
Albert Herring (Nancy) with the Calgary Opera and many appearances with the Edmonton Opera.
</item 12>

<item 13>
Young and Wild (album)
Young and Wild is a compilation by Cherie & Marie Currie.

 This album has all 10 original tracks from Messin' with the Boys, six songs from Beauty's Only Skin Deep, three songs Cherie Currie sang with The Runaways, and
one new track co-written by Marie Currie, "Longer Than Forever".

 "Longer Than Forever" was the B side of the single "Since You Been Gone".
</item 13>

<item 14>
Shela (Japanese singer)
Shela (シェラ ) is a Japanese Pop singer and actress made a debut under avex trax label.

 Before her career started, shela was the lead vocalist and saxophonist of the three member band FBI from 1997 to 1998.

 In 1999 she signed with avex trax, and embarked on a solo career.

 In 2004 she joined the band, sunny-side up, and split with the original line-up in 2005.

 As of 2009 shela has made her comeback currently signed to the indie label Rosso Records.
</item 14>

<item 15>
Strawberry Saroyan
Strawberry Saroyan (born 1970) is a journalist and author.

 The daughter of Aram Saroyan and granddaughter of playwright William Saroyan and actress Carol Matthau, she spent her childhood in Bolinas, California.

 She has a sister named Cream.

 She writes for the New York Times Style section and is the author of "".
</item 15>

<item 16>
CeCe Peniston’s 1998 “Nobody Else,” intended to lead a canceled album, never appeared on its planned compilation; she later released two Silk singles. Cherie
Currie’s 2015 *Reverie* ended a 35-year album gap and was Kim Fowley’s final production; her son finished it after Fowley died. *Young and Wild* compiles Currie
sisters’ recordings and a new song. Their 1980 *Messin’ with the
</item 16>

<item 17>
Terri Nunn
Terri Kathleen Nunn (born June 26, 1961), is an American singer and actress.

 She is best known as the lead vocalist of the new wave/synthpop band Berlin.
</item 17>

<item 18>
Briana Corrigan
Briana Corrigan (born 30 May 1965) is a Northern Irish singer.

 She was the first female singer for The Beautiful South, from 1988 to 1992.
</item 18>

<item 19>
Park So-yeon (singer)
Park So-yeon (born October 5, 1987), better known mononymously as Soyeon, is a South Korean singer and actress.

 She is best known as the former main vocalist and member of South Korean girl group T-ara.
</item 19>

<item 20>
Sonya Scarlet
Sonya Scarlet (born 2 April 1980) is the singer and lyricist of the Italian extreme gothic metal band Theatres des Vampires.
</item 20>
=== END ITEM id=3833c99462e6d637 ===

=== ITEM id=671e7539c1fe52ca ===
Gold sentences and facts:
Sentence 0: In the aftermath of the disputed 1824 presidential election , the separate factions took on many characteristics of parties in their own right . Adams ' supporters , in league with Clay , favored modernization , banks , industrial development and federal spending for roads and other internal improvements , which the Old Republicans and the Jackson men usually opposed . Writing in his personal journal on December 13 , 1826 , President Adams noted the difficulty he faced in attempting to be nonpartisan in appointing men to office :
  Fact 0.0: After the disputed 1824 presidential election, the separate factions took on many characteristics of parties in their own right.
  Fact 0.1: Adams' supporters, in league with Clay, favored modernization.
  Fact 0.2: Adams' supporters, in league with Clay, favored banks.
  Fact 0.3: Adams' supporters, in league with Clay, favored industrial development.
  Fact 0.4: Adams' supporters, in league with Clay, favored federal spending for roads and other internal improvements.
  Fact 0.5: The Old Republicans and the Jackson men usually opposed these positions.
  Fact 0.6: President Adams wrote in his personal journal on December 13, 1826.
  Fact 0.7: President Adams noted in his personal journal on December 13, 1826 the difficulty he faced in attempting to be nonpartisan in appointing men to office.

Retrieved items:
<item 1>
Democratic-Republican Party
Democratic - Republican party - wikipedia Democratic - Republican party Jump to : navigation , search Not to be confused with the Democratic or the Republican
Party of the United States . `` Democratic Republican '' redirects here . For other uses , see Democratic Republican ( disambiguation ) . Democratic -
Republican Party Other name Jefferson Republicans Leader Thomas Jefferson James Madison James Monroe John Quincy Adams Founded 1792 ( 1792 ) Dissolved 1825 (
1825 ) Preceded by Anti-Administration party Succeeded by Democratic Party ( Jacksonians ) National Republican Party ( Anti-Jacksonians ) Ideology Agrarianism
Anti-Federalism Jeffersonianism Republicanism Colors Red White Blue Politics of United States Political parties Elections The Democratic - Republican Party was
an American political party formed by Thomas Jefferson and James Madison between 1791 and 1793 to oppose the centralizing policies of the new Federalist Party
run by Alexander Hamilton , who was secretary of the treasury and chief architect of George Washington 's administration . From 1801 to 1825 , the new party
controlled the presidency and Congress as well as most states during the First Party System .
</item 1>

<item 2>
Democratic-Republican Party
Foreign affairs took a leading role in 1794 -- 1795 as the Republicans vigorously opposed the Jay Treaty with Britain , which was then at war with France .
Republicans saw France as more democratic after its revolution , while Britain represented the hated monarchy . The party denounced many of Hamilton 's measures
as unconstitutional , especially the national bank . The party was strongest in the South and weakest in the Northeast . It demanded states ' rights as
expressed by the `` Principles of 1798 '' articulated in the Kentucky and Virginia Resolutions that would allow states to nullify a federal law . Above all ,
the party stood for the primacy of the yeoman farmers . Republicans were deeply committed to the principles of republicanism , which they feared were threatened
by the supposed monarchical tendencies of the Hamiltonian Federalists . The party came to power in 1801 with the election of Jefferson in the 1800 presidential
election . The Federalists -- too elitist to appeal to most people -- faded away and totally collapsed after 1815 . Despite internal divisions , the Republicans
dominated the First Party System until partisanship itself withered away during the Era of Good Feelings after 1816 .
</item 2>

<item 3>
Democratic-Republican Party
HuffPost . Retrieved August 30 , 2017 . Jump up ^ `` Democratic - Republican Party '' . Encyclopædia Britannica . July 20 , 1998 . Retrieved August 30 , 2017 .
The Republicans contended that the Federalists harboured aristocratic attitudes and that their policies placed too much power in the central government and
tended to benefit the affluent at the expense of the common man . Jump up ^ `` Democratic - Republican Party '' . The Gilder Lehrman Institute of American
History . Retrieved December 7 , 2014 . Jump up ^ Susan Dunn ( 2004 ) . Jefferson 's Second Revolution : The Election of 1800 and the Triumph of Republicanism .
Houghton Mifflin Harcourt . p. 279 . ISBN 0618131647 . Jump up ^ Paul Kleppner , et . al .
</item 3>

<item 4>
Democratic-Republican Party
Prince , Carl E. New Jersey 's Jeffersonian Republicans : The Genesis of an Early Party Machine , 1789 -- 1817 ( 1967 ) Risjord ; Norman K. Chesapeake Politics
, 1781 -- 1800 ( 1978 ) on Virginia and Maryland Tinkcom , Harry M. The Republicans and Federalists in Pennsylvania , 1790 -- 1801 ( 1950 ) Young , Alfred F.
The Democratic Republicans of New York : The Origins , 1763 -- 1797 ( 1967 ) Newspapers ( edit ) Humphrey , Carol Sue The Press of the Young Republic , 1783 --
1833 ( 1996 ) Knudson , Jerry W. Jefferson And the Press : Crucible of Liberty ( 2006 ) how 4 Republican and 4 Federalist papers covered election of 1800 ;
Thomas Paine ; Louisiana Purchase ; Hamilton - Burr duel ; impeachment of Chase ; and the embargo Jeffrey L. Pasley .
</item 4>

<item 5>
Democratic-Republican Party
I scarcely know myself which is most to be deprecated , a consolidation , or dissolution of the states . The horrors of both are beyond the reach of human
foresight . In the aftermath of the disputed 1824 presidential election , the separate factions took on many characteristics of parties in their own right .
Adams ' supporters , in league with Clay , favored modernization , banks , industrial development and federal spending for roads and other internal improvements
, which the Old Republicans and the Jackson men usually opposed . Writing in his personal journal on December 13 , 1826 , President Adams noted the difficulty
he faced in attempting to be nonpartisan in appointing men to office : And it is upon the occasion of appointments to office that all the wormwood and the gall
of the old party hatred ooze out . Not a vacancy to any office occurs but there is a distinguished federalist started and pushed home as a candidate to fill it
-- always well qualified , sometimes in an eminent degree , and yet so obnoxious to the Republican party that he can not be appointed without exciting a
vehement clamor against him and against the Administration .
</item 5>

<item 6>
Democratic-Republican Party
Jefferson came in second in the electoral college ( at the time , its balloting could not distinguish between President and Vice President ) and became Vice
President . He would become a consistent and strong opponent of the policies of the John Adams administration . Jefferson and Madison were deeply upset by the
unconstitutionality of the Alien and Sedition Acts of 1798 and they secretly wrote the Kentucky and Virginia Resolutions , which called on state legislatures to
nullify unconstitutional laws . However , the other states did not follow suit and several rejected the notion that states could nullify federal law . The
Republican critique of federalism became wrapped in the slogan of `` Principles of 1798 '' , which became the hallmark of the party . The most important of
these principles were states ' rights , opposition to a strong national government , distrust of the federal courts and opposition to the navy and the national
bank . The party saw itself as a champion of republicanism and denounced the Federalists as supporters of monarchy and aristocracy . The party coalesced around
Jefferson , who diligently maintained extensive correspondence with like - minded Republican leaders throughout the country .
</item 6>

<item 7>
Democratic-Republican Party
On rare occasions a Senator resigned rather than follow instructions . The opposition Federalist Party quickly declined , suffering from a lack of leadership
after the death of Hamilton and the retirement of John Adams . It revived briefly in opposition to the War of 1812 , but the extremism of its Hartford
Convention of 1815 utterly destroyed it as a political force . National debt ( edit ) Jefferson and Albert Gallatin focused on the danger that the public debt ,
unless it was paid off , would be a threat to republican values . They were appalled that Hamilton was increasing the national debt and using it to solidify his
Federalist base . Gallatin was the Republican Party 's chief expert on fiscal issues and as Treasury Secretary under Jefferson and Madison worked hard to lower
taxes and lower the debt , while at the same time paying cash for the Louisiana Purchase and funding the War of 1812 .
</item 7>

<item 8>
Democratic-Republican Party
Jump up ^ Paul Kleppner , et . al . The Evolution of American Electoral Systems ( 1981 ) , ch 3 Jump up ^ James Madison to Thomas Jefferson , March 2 , 1794 ``
I see by a paper of last evening that even in New York a meeting of the people has taken place , at the instance of the Republican Party , and that a committee
is appointed for the like purpose . '' Thomas Jefferson to President Washington , May 23 , 1792 `` The republican party , who wish to preserve the government in
its present form , are fewer in number . They are fewer even when joined by the two , three , or half dozen anti-federalists ... '' Jump up ^ William Nesbit
Chambers , Political Parties in a New Nation : The American Experience , 1776 -- 1809 ( 1963 ) pp 81 -- 91 . Jump up ^ Saul Cornell , The Other Founders :
Anti-Federalism and the Dissenting Tradition in America , 1788 -- 1828 ( 1999 ) Jump up ^ Elkins and McKitrick , The Age of Federalism p. 288 .
</item 8>

<item 9>
Democratic-Republican Party
It began in 1791 as one faction in Congress and included many politicians who had been opposed to the new constitution . They called themselves `` Republicans
'' after their ideology , republicanism . They distrusted the Federalist commitment to republicanism . The party splintered in 1824 into the Jacksonian movement
( which became the Democratic Party in 1828 ) and the short - lived National Republican Party ( later succeeded by the Whig Party ) . The term `` Democratic -
Republican '' is used especially by modern political scientists for the first `` Republican Party '' ( as opposed to the modern Republican Party founded in 1854
) . It is also known as the Jeffersonian Republicans . Historians typically use the title `` Republican Party '' . An `` Anti-Administration '' faction met
secretly in the national capital ( Philadelphia ) to oppose Hamilton 's financial programs . Jefferson denounced the programs as leading to monarchy and
subversive of republicanism . Jefferson needed to have a nationwide party to challenge the Federalists , which Hamilton was building up with allies in major
cities .
</item 9>

<item 10>
Compromise of 1877
He was more interested in ensuring that the Radical state government in Louisiana was abandoned than in any southern railroad . Vincent DeSantis argues that the
Republican Party abandoned Southern blacks to the rule of the racist Democratic Party in order to gain the support of Democrats for Hayes ' presidency . In any
case , Reconstruction ended . The dominance of the Democratic Party in the South was cemented with the ascent of the `` Redeemer '' governments that displaced
the Republican governments . After 1877 , support for white supremacy generally caused whites to vote for Democrats and the region became known as the `` Solid
South . '' Until the end of the 19th century , black Republicans continued to elect numerous candidates to local office , although Democrats controlled most
state representative and statewide seats , except for a brief period of fusion governments supported by Republicans and Populists . The majority of white voters
supported national Democratic candidates well into the 20th century before shifting to the Republican Party . This later shift to the Republican party followed
the 1964 Civil Rights Act , which was introduced by Democratic President Lyndon B. Johnson and supported by most Republicans and northern Democrats .
</item 10>

<item 11>
Democratic-Republican Party
However , the key battles to choose electors occurred in the states , not in the caucus . In many cases , legislatures still chose electors ; and in others ,
the election of electors was heavily influenced by local parties that were heavily controlled by relatively small groups of officials . Without a significant
Federalist opposition , the need for party unity was greatly diminished and the party 's organization faded away . James Monroe ran under the party 's banner in
the 1820 election and built support by consensus . Monroe faced no serious rival and was nearly unanimously elected by the electoral college . The party 's
historic domination by the Virginian delegation faded as New York and Pennsylvania became more important . In the 1824 election , most of the party in Congress
boycotted the caucus ; only a small rump group backed William Crawford . The Crawford faction included most `` Old Republicans '' -- those who remained
committed to states ' rights and the Principles of 1798 and were distrustful of the nationalizing program promoted by Henry Clay and John C. Calhoun .
</item 11>

<item 12>
Democratic-Republican Party
Thomas Jefferson wrote on the state of party politics in the early 1820s : An opinion prevails that there is no longer any distinction , that the republicans &
Federalists are completely amalgamated but it is not so . The amalgamation is of name only , not of principle . All indeed call themselves by the name of
Republicans , because that of Federalists was extinguished in the battle of New Orleans . But the truth is that finding that monarchy is a desperate wish in
this country , they rally to the point which they think next best , a consolidated government . Their aim is now therefore to break down the rights reserved by
the constitution to the states as a bulwark against that consolidation , the fear of which produced the whole of the opposition to the constitution at its birth
. Hence new Republicans in Congress , preaching the doctrines of the old Federalists , and the new nick - names of Ultras and Radicals . But I trust they will
fail under the new , as the old name , and that the friends of the real constitution and union will prevail against consolidation , as they have done against
monarchism .
</item 12>

<item 13>
Democratic-Republican Party
Tompkins 1818 / 1819 30 / 42 5 1820 / 1821 39 / 46 9 1822 / 1823 33 / 48 6 See also ( edit ) Anti-Federalism History of the United States Democratic Party
Jacksonian democracy Jeffersonian democracy List of political parties in the United States References ( edit ) Jump up ^ Ohio History Connection . `` Democratic
- Republican Party '' . Ohio History Central . Retrieved August 30 , 2017 . Democratic - Republicans favored keeping the U.S. economy based on agriculture and
said that the U.S. should serve as the agricultural provider for the rest of the world ( ... ) . Economically , the Democratic - Republicans wanted to remain a
predominantly agricultural nation , ( ... ) . Jump up ^ `` Anti-Federalist vs. Federalist '' . Diffen . Jump up ^ Rich Rubino ( June 13 , 2013 ) . `` Democratic
and Republican Ideologies Undergo Dramatic Role Reversal '' . HuffPost . Retrieved August 30 , 2017 .
</item 13>

<item 14>
Democratic-Republican Party
The new party set up newspapers that made withering critiques of Hamiltonianism , extolled the yeoman farmer , argued for strict construction of the
Constitution , favored the French Revolution , strongly opposed Great Britain and called for stronger state governments than the Federalist Party was proposing
. Presidential elections of 1792 and 1796 ( edit ) The elections of 1792 were the first ones to be contested on anything resembling a partisan basis . In most
states the congressional elections were recognized , as Jefferson strategist John Beckley put it , as a `` struggle between the Treasury department and the
republican interest '' . In New York , the candidates for governor were John Jay , a Federalist ; and incumbent George Clinton , who was allied with Jefferson
and the Republicans . Four states ' electors voted for Clinton and one ( Kentucky ) for Jefferson for Vice President in opposition to incumbent John Adams as
well as casting their votes for President Washington . Before 1804 , electors cast two votes together without differentiation as to which office was to be
filled by which candidate . In the 1796 election , the party made its first bid for the presidency with Jefferson as its presidential candidate and Aaron Burr
as its vice presidential candidate .
</item 14>

<item 15>
Democratic-Republican Party
The modern Republican Party was formed in 1854 to oppose the expansion of slavery . Many former Whig party leaders ( such as Abraham Lincoln -- modern
Republican Party supporters still sometimes refer to themselves as `` the party of Lincoln '' ) and former Free Soil Party leaders joined the newly formed
anti-slavery party . The party sought to combine Jefferson 's ideals of liberty and equality with Clay 's program of using an active government to modernize the
economy . Presidents ( edit ) Four United States Presidents were elected following a process that selected them as a national nominee of the Democratic -
Republican party . # Name Portrait State Presidency start date Presidency end date Thomas Jefferson Virginia March 4 , 1801 March 4 , 1809 James Madison
Virginia March 4 , 1809 March 4 , 1817 5 James Monroe Virginia March 4 , 1817 March 4 , 1825 6 John Quincy Adams Massachusetts March 4 , 1825 March 4 , 1829
Electoral History ( edit ) Presidential elections ( edit ) Election Candidate Running mate Votes Vote % Electoral votes + / - Outcome of election 1796 Thomas
Jefferson Aaron Burr 31,115 46.
</item 15>

<item 16>
Democratic-Republican Party
Washington frequently decried the growing sense of `` party '' emerging from the internal battles among Jefferson , Madison , Hamilton , Adams and others in his
administration . As warfare in Europe increased , the two factions increasingly made foreign policy the central political issue of the day . The Republicans
wanted to maintain the 1778 alliance with France , which had overthrown the monarchy and aristocracy and become a republic . Even though Britain was by far
United States ' leading trading partner , Republicans feared that increased trade would undermine republicanism . The Republicans distrusted Hamilton 's
national bank and rejected his premise that a national debt was good for the country as Republicans said they were both forms of corruption . They strongly
distrusted the elitism of Hamilton 's circle , denouncing it as `` aristocratic '' ; and they called for states ' rights lest the Federalists centralize ever
more power in the national governments . The intense debate over the Jay Treaty in 1794 -- 1795 transformed those opposed to Hamilton 's policies from a loose
movement into a true political party .
</item 16>

<item 17>
Democratic-Republican Party
Jefferson and Madison often used the terms `` republican '' and `` Republican party '' in their letters . The 1804 Convention of Republican members of Congress
that renominated Jefferson described itself as a `` regular republican caucus '' . The name Democratic - Republican was used by contemporaries only occasionally
. The term `` republican '' was in widespread usage from the 1770s to describe the type of government the break - away colonies wanted to form : a republic of
three separate branches of government derived from some principles and structure from ancient republics ; especially the emphasis on civic duty and the
opposition to corruption , elitism , aristocracy and monarchy . The word is used in the United States Constitution . Legacy ( edit ) Further information : First
Party System and Second Party System A split appeared in the then Republican party during the 1824 elections ( at the end of the Monroe administration ) . When
the election was thrown to the House of Representatives , Henry Clay backed John Quincy Adams to deny the presidency to Andrew Jackson , a longtime political
rival . Jackson defeated Adams in 1828 and in the next election the first Democratic national convention took place in Baltimore , Maryland on May 21 -- 23 ,
1832 .
</item 17>

<item 18>
Democratic-Republican Party
The party selected its presidential candidates in a caucus of members of Congress . They included Thomas Jefferson ( nominated 1796 ; elected 1800 -- 1801 ,
1804 ) , James Madison ( 1808 , 1812 ) and James Monroe ( 1816 , 1820 ) . By 1824 , the caucus system had practically collapsed . After 1800 , the party
dominated Congress and most state governments outside New England . By 1824 , the party was also split four ways and lacked a center , as the First Party System
collapsed . The emergence of the Second Party System in the 1830s realigned the old factions . One remnant followed Andrew Jackson and Martin Van Buren into the
new Democratic Party by 1828 . Another remnant led by John Quincy Adams and Henry Clay formed the National Republicans in 1828 , which developed into the Whig
Party by 1835 .
</item 18>

<item 19>
Democratic-Republican Party
eds . Beyond the Founders : New Approaches to the Political History of the Early American Republic ( 2004 ) Ray , Kristofer . `` The Republicans Are the Nation
? Thomas Jefferson , William Duane , and the Evolution of the Republican Coalition , 1809 -- 1815 . '' American Nineteenth Century History 14.3 ( 2013 ) : 283
-- 304 . Risjord , Norman K. ; The Old Republicans : Southern Conservatism in the Age of Jefferson ( 1965 ) on the Randolph faction . Sharp , James Roger .
American Politics in the Early Republic : The New Nation in Crisis ( 1993 ) detailed narrative of 1790s Smelser , Marshall . The Democratic Republic 1801 --
1815 ( 1968 ) , survey of political history Van Buren , Martin . Van Buren , Abraham , Van Buren , John , ed . Inquiry Into the Origin and Course of Political
Parties in the United States ( 1867 ) ( ISBN 1 - 4181 - 2924 - 0 ) Wiltse , Charles Maurice .
</item 19>

<item 20>
Democratic-Republican Party
Politicians ever since have used the issue of a high national debt to denounce the other party for profligacy and a threat to fiscal soundness and the nation 's
future . Monroe and Adams ( 1816 -- 1828 ) ( edit ) In rapidly expanding western states , the Federalists had few supporters . Every state had a distinct
political geography that shaped party membership . In Pennsylvania , the Republicans were weakest around Philadelphia and strongest in Scots - Irish settlements
in the west . Members came from all social classes , but came predominantly from the poor , subsistence farmers , mechanics and tradesmen . After the War of
1812 , partisanship subsided across the young republic -- people called it the Era of Good Feelings . James Monroe narrowly won the party 's nomination for
President in Congress over William Crawford in 1816 and defeated Federalist Rufus King in the general election . In the early years of the party , the key
central organization grew out of caucuses of Congressional leaders in Washington . However , the key battles to choose electors occurred in the states , not in
the caucus .
</item 20>
=== END ITEM id=671e7539c1fe52ca ===

=== ITEM id=d3fffd21adadbe4c ===
Gold sentences and facts:
Sentence 0: In negotiation theory , the best alternative to a negotiated agreement or BATNA is the most advantageous alternative course of action a party can take if negotiations fail and an agreement can not be reached . BATNA is the key focus and the driving force behind a successful negotiator . A party should generally not accept a worse resolution than its BATNA . Care should be taken , however , to ensure that deals are accurately valued , taking into account all considerations , such as relationship value , time value of money and the likelihood that the other party will live up to their side of the bargain . These other considerations are often difficult to value , since they are frequently based on uncertain or qualitative considerations , rather than easily measurable and quantifiable factors .
  Fact 0.0: In negotiation theory, the best alternative to a negotiated agreement (BATNA) is the most advantageous course of action a party can take if negotiations fail and no agreement can be reached.
  Fact 0.1: BATNA is the key focus of a successful negotiator.
  Fact 0.2: BATNA is the driving force behind a successful negotiator.
  Fact 0.3: A party should generally not accept a resolution worse than its BATNA.
  Fact 0.4: Care should be taken to ensure that deals are accurately valued.
  Fact 0.5: Deal valuation should take into account all considerations.
  Fact 0.6: Relationship value is a consideration in valuing a deal.
  Fact 0.7: Time value of money is a consideration in valuing a deal.
  Fact 0.8: The likelihood that the other party will live up to its side of the bargain is a consideration in valuing a deal.
  Fact 0.9: The other considerations are often difficult to value.
  Fact 0.10: The other considerations are frequently based on uncertain or qualitative considerations.
  Fact 0.11: The other considerations are qualitative rather than easily measurable and quantifiable factors.

Retrieved items:
<item 1>
Best alternative to a negotiated agreement
( 2004 ) . `` Cultural Differences and Cognitive Dynamics : Expanding the Cognitive Perspective on Negotiation '' . In Gelfand , Michele J. ; Brett , Jeanne M.
The Handbook of Negotiation and Culture . Stanford University Press . pp. 45 -- 70 . ISBN 978 - 0 - 8047 - 4586 - 4 . Jump up ^ Myerson , Roger B. `` Nash
Equilibrium and the History of Economic Theory '' ( PDF ) . Nash Equilibrium and the History of Economic Theory . Journal of Economic Literature . Retrieved 1
October 2012 . Jump up ^ Hawkins and Steiner , Jeff and Neil . `` The Nash Equilibrium Meets Batna '' ( PDF ) . Gamed Therory Varied Uses in ADR . Harvard
University Press . Archived from the original ( PDF ) on February 28 , 2013 . Retrieved 1 October 2012 .
</item 1>

<item 2>
Bond (finance)
An alternative process for bond issuance , which is commonly used for smaller issues and avoids this cost , is the private placement bond . Bonds sold directly
to buyers may not be tradeable in the bond market . Historically an alternative practice of issuance was for the borrowing government authority to issue bonds
over a period of time , usually at a fixed price , with volumes sold on a particular day dependent on market conditions . This was called a tap issue or bond
tap . Features ( edit ) Principal ( edit ) 1978 $1,000 U.S. Treasury Bond Nominal , principal , par , or face amount is the amount on which the issuer pays
interest , and which , most commonly , has to be repaid at the end of the term . Some structured bonds can have a redemption amount which is different from the
face amount and can be linked to performance of particular assets . Maturity ( edit ) The issuer has to repay the nominal amount on the maturity date . As long
as all due payments have been made , the issuer has no further obligations to the bond holders after the maturity date .
</item 2>

<item 3>
Best alternative to a negotiated agreement
Contents ( hide ) 1 Overview 2 History 3 See also 4 References 5 External links Overview ( edit ) The BATNA is often seen by negotiators not as a safety net ,
but rather as a point of leverage in negotiations . Although a negotiator 's alternative options should , in theory , be straightforward to evaluate , the
effort to understand which alternative represents a party 's BATNA is often not invested . Options need to be actual and actionable to be of value , however
without the investment of time , options will frequently be included that fail on one of these criteria . Most managers overestimate their BATNA whilst
simultaneously investing too little time into researching their real options . This can result in poor or faulty decision making and negotiating result .
Negotiators also need to be aware of the other negotiator 's BATNA and to identify how it compares to what they are offering . Some people may adopt aggressive
, coercive , threatening and / or deceptive techniques , this is known as a hard negotiation style ; a theoretical example of this is adversarial approach style
negotiation . Others may employ a soft style , which is friendly , trusting , compromising , and conflict avoiding .
</item 3>

<item 4>
Best alternative to a negotiated agreement
See also ( edit ) Conflict resolution research Opportunity cost References ( edit ) Jump up ^ Best Alternative to a Negotiated Agreement Negotiation Experts
Jump up ^ Best Alternative to a Negotiated Agreement YArooms Jump up ^ Negotiation , Readings , Exercises and Cases , Roy J. Lewicki ^ Jump up to : Nolan -
Haley , Jaqueline M ( 2001 ) . Alternative Dispute Resolution in a Nutshell . Thomson West . pp. 39 -- 50 . ISBN 978 - 0 - 314 - 18014 - 8 . ^ Jump up to :
Fisher and Ury , Roger and William ( 2011 ) . Getting to YES . Penguin Books . pp. 1 -- 170 . ISBN 978 - 0 - 14 - 311875 - 6 . Jump up ^ Gulliver , P.H ( 1979 )
. Disputes and Negotiation : A Cross Culture Perspective . Academic Press . p. 287 . Jump up ^ Morris , Michael W. ; Gelfand , Michele J. ( 2004 ) .
</item 4>

<item 5>
Best alternative to a negotiated agreement
Others may employ a soft style , which is friendly , trusting , compromising , and conflict avoiding . According to Fisher and Ury , when hard negotiators meet
soft negotiators , the hard negotiators usually win their position , but at the cost of potentially damaging the long term relationship between the parties .
Attractive alternatives are needed to develop a strong BATNA . In the best - selling book Getting to YES : Negotiating Agreement Without Giving In , the authors
give 3 suggestions of how to accomplish this : Inventing a list of actions one might take if no agreement is reached Converting some of the more promising ideas
and transforming them into tangible and partial alternatives Selecting the alternative that sounds best In negotiations involving different cultures , all
parties need to account for cultural cognitive behaviors and should not let judgments and biases affect the negotiation . The individual should be separate from
the objective . The purpose here , as Gulliver mentions , is for negotiation parties to be aware . Preparation at all levels , including prejudice - free
thoughts , emotion - free behavior , bias - free behavior are helpful according to Morris and Gelfand .
</item 5>

<item 6>
Best alternative to a negotiated agreement
History ( edit ) BATNA was developed by negotiation researchers Roger Fisher and William Ury of the Harvard Program on Negotiation ( PON ) , in their series of
books on Principled negotiation that started with Getting to YES , unwittingly duplicating the game theory concept of a disagreement point from bargaining
problems pioneered by Nobel Laureate John Forbes Nash decades earlier . A Nash Equilibrium is reached among a group of players when no player can benefit from
changing strategies if every other player sticks to their current strategy . For example , Amy and Phil are in Nash Equilibrium if Amy is making the best
decision she can , taking into account Phil 's decision , and Phil is making the best decision he can , taking into account Amy 's decision . Likewise , a group
of players are in Nash Equilibrium if each one is making the best decision that he or she can , taking into account the decisions of the others .
</item 6>

<item 7>
Best alternative to a negotiated agreement
Retrieved 1 October 2012 . External links ( edit ) BATNA Explained by David Venter Alternative definition of BATNA Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Best_alternative_to_a_negotiated_agreement&oldid=819966880 '' Categories : Negotiation Dispute resolution Business
terms Hidden categories : Articles needing more detailed references Articles needing additional references from July 2013 All articles needing additional
references All articles lacking reliable references Articles lacking reliable references from July 2013 All articles with unsourced statements Articles with
unsourced statements from October 2007 Articles lacking reliable references from February 2015 Wikipedia articles needing page number citations from July 2013
Talk Contents About Wikipedia Deutsch Español Հայերեն Polski Edit links This page was last edited on 12 January 2018 , at 08 : 19 . Text is available under the
Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy .
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization .
</item 7>

<item 8>
Best alternative to a negotiated agreement
, a non-profit organization . About Wikipedia
</item 8>

<item 9>
Best alternative to a negotiated agreement
Best alternative to a negotiated agreement - wikipedia Best alternative to a negotiated agreement Jump to : navigation , search This article needs additional
citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . (
July 2013 ) ( Learn how and when to remove this template message ) In negotiation theory , the best alternative to a negotiated agreement or BATNA is the most
advantageous alternative course of action a party can take if negotiations fail and an agreement can not be reached . BATNA is the key focus and the driving
force behind a successful negotiator . A party should generally not accept a worse resolution than its BATNA . Care should be taken , however , to ensure that
deals are accurately valued , taking into account all considerations , such as relationship value , time value of money and the likelihood that the other party
will live up to their side of the bargain . These other considerations are often difficult to value , since they are frequently based on uncertain or
qualitative considerations , rather than easily measurable and quantifiable factors .
</item 9>

<item 10>
Board of directors
This does not mean , however , that the board can not agree to the company entering into a contract which binds the company to a certain course , even if
certain actions in that course will require further board approval . The company remains bound , but the directors retain the discretion to vote against taking
the future actions ( although that may involve a breach by the company of the contract that the board previously approved ) . `` Conflict of duty and interest
'' ( edit ) As fiduciaries , the directors may not put themselves in a position where their interests and duties conflict with the duties that they owe to the
company . The law takes the view that good faith must not only be done , but must be manifestly seen to be done , and zealously patrols the conduct of directors
in this regard ; and will not allow directors to escape liability by asserting that his decision was in fact well founded . Traditionally , the law has divided
conflicts of duty and interest into three sub-categories .
</item 10>
=== END ITEM id=d3fffd21adadbe4c ===

=== ITEM id=134c39c0b4a427f9 ===
Gold sentences and facts:
Sentence 0: The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right : Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian Stewart Dick Taylor Bill Wyman Mick Taylor
  Fact 0.0: The Rolling Stones performed at Summerfest in Milwaukee in 2015.
  Fact 0.1: The photo shows, from left to right, Charlie Watts, Ronnie Wood, Mick Jagger and Keith Richards.
  Fact 0.2: The Rolling Stones have origin London, England.
  Fact 0.3: The Rolling Stones' genres are rock and blues.
  Fact 0.4: The Rolling Stones have been active from 1962 to the present.
  Fact 0.5: The Rolling Stones' labels include Decca, London, Rolling Stones, Virgin, ABKCO, Interscope, and Polydor.
  Fact 0.6: The Rolling Stones' associated acts include The New Barbarians, Billy Preston, Faces, The Pretty Things, John Mayall & the Bluesbreakers, and Bill Wyman's Rhythm Kings.
  Fact 0.7: The Rolling Stones' website is rollingstones.com.
  Fact 0.8: The current members of the Rolling Stones are Mick Jagger, Keith Richards, Charlie Watts, and Ronnie Wood.
  Fact 0.9: The past members of the Rolling Stones include Brian Jones, Ian Stewart, Dick Taylor, Bill Wyman, and Mick Taylor.
Sentence 1: Mick Jagger -- vocals , harmonica , rhythm guitar , percussion , keyboards ( 1962 -- present ) Keith Richards -- rhythm and lead guitar , bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing vocals ( 1975 -- present )
  Fact 1.0: Mick Jagger plays vocals, harmonica, rhythm guitar, percussion, and keyboards, and has been active from 1962 to the present.
  Fact 1.1: Keith Richards plays rhythm and lead guitar, bass guitar, and vocals, and has been active from 1962 to the present.
  Fact 1.2: Charlie Watts plays drums and percussion, and has been active from 1963 to the present.
  Fact 1.3: Ronnie Wood plays lead and rhythm guitar, bass guitar, and backing vocals, and has been active from 1975 to the present.
Sentence 2: The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums ) , and Ian Stewart ( piano ) . Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell ( 1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when Jones was dealing with personal troubles and legal issues .
  Fact 2.0: The Rolling Stones are an English rock band.
  Fact 2.1: The Rolling Stones were formed in London, England in 1962.
  Fact 2.2: The first stable line-up of the Rolling Stones consisted of Brian Jones, Mick Jagger, Keith Richards, Bill Wyman, Charlie Watts, and Ian Stewart.
  Fact 2.3: Brian Jones played guitar and harmonica in the first stable line-up.
  Fact 2.4: Mick Jagger was the lead vocalist in the first stable line-up.
  Fact 2.5: Keith Richards played guitar and backing vocals in the first stable line-up.
  Fact 2.6: Bill Wyman played bass in the first stable line-up.
  Fact 2.7: Charlie Watts played drums in the first stable line-up.
  Fact 2.8: Ian Stewart played piano in the first stable line-up.
  Fact 2.9: Ian Stewart was removed from the official line-up in 1963.
  Fact 2.10: Ian Stewart continued as a touring member of the Rolling Stones until his death in 1985.
  Fact 2.11: Brian Jones left the Rolling Stones less than a month before his death in 1969.
  Fact 2.12: Mick Taylor replaced Brian Jones in the band.
  Fact 2.13: Mick Taylor remained in the band until 1974.
  Fact 2.14: Ronnie Wood took Mick Taylor's place in 1975 after Taylor left the band.
  Fact 2.15: Ronnie Wood has been on guitar in tandem with Keith Richards ever since 1975.
  Fact 2.16: Darryl Jones joined the Rolling Stones as their touring bassist after Bill Wyman's departure in 1993.
  Fact 2.17: Bill Wyman departed from the Rolling Stones in 1993.
  Fact 2.18: Nicky Hopkins was a touring keyboardist for the Rolling Stones from 1967 to 1982.
  Fact 2.19: Ian McLagan was a touring keyboardist for the Rolling Stones from 1978 to 1981.
  Fact 2.20: Billy Preston was a touring keyboardist for the Rolling Stones through the mid-1970s.
  Fact 2.21: Chuck Leavell has been a touring keyboardist for the Rolling Stones since 1982.
  Fact 2.22: The band was first led by Brian Jones.
  Fact 2.23: Jagger and Richards became the band's songwriters.
  Fact 2.24: Jagger and Richards assumed leadership of the band when Brian Jones was dealing with personal troubles and legal issues.

Retrieved items:
<item 1>
The Rolling Stones
According to Richards , Jones named the band during a phone call to Jazz News . When asked by a journalist for the band 's name , Jones saw a Muddy Waters LP
lying on the floor ; one of the tracks was `` Rollin ' Stone '' . 1962 -- 1964 : building a following ( edit ) The back room of what was the Crawdaddy Club in
Richmond , London where the Rolling Stones had their first residency in 1963 Jones , Jagger , Richards , Stewart and Taylor played a gig billed as `` the Rollin
' Stones '' on 12 July 1962 , at the Marquee Club in London . Shortly afterwards the band went on their first tour of the UK , which they called a `` training
ground '' tour , because it was a new experience for all of them . Their material included the Chicago blues as well as Chuck Berry and Bo Diddley songs . At
that time , the line - up included neither bassist Bill Wyman , who joined in December 1962 , nor drummer Charlie Watts , who joined in January 1963 , thus
completing the band 's original rhythm section .
</item 1>

<item 2>
The Rolling Stones
keyboards , piano , backing vocals ( 1962 -- 1993 ; guest 2012 ) Early members Dick Taylor -- bass guitar ( 1962 ) Ricky Fenson -- bass guitar ( 1962 -- 1963 )
Colin Golding -- bass guitar ( 1962 -- 1963 ) Tony Chapman -- drums ( 1962 -- 1963 ) Carlo Little -- drums ( 1962 -- 1963 ) Current touring members Chuck
Leavell -- keyboards , backing vocals ( 1982 -- present ) Bernard Fowler -- backing vocals , percussion ( 1989 -- present ) Darryl Jones -- bass guitar ,
backing vocals ( 1993 -- present ) Matt Clifford -- keyboards , French horn , musical integrator ( 1989 -- 1990 , 2012 -- present ) Tim Ries -- saxophone ,
keyboards ( 1999 -- present ) Karl Denson -- saxophone ( 2014 -- present ) Sasha Allen -- backing vocals , co-lead vocals on `` Gimme Shelter '' ( 2016 --
present ) Former touring musicians Bobby Keys -- saxophone ( 1969 -- 1973 ; 1981 -- 2014 ;
</item 2>

<item 3>
The Rolling Stones
Stewart was removed from the official line - up in 1963 but continued as a touring member until his death in 1985 . Jones left the band less than a month before
his death in 1969 , having already been replaced by Mick Taylor , who remained until 1974 . After Taylor left the band , Ronnie Wood took his place in 1975 and
has been on guitar in tandem with Richards ever since . Following Wyman 's departure in 1993 , Darryl Jones joined as their touring bassist . Touring
keyboardists for the band have been Nicky Hopkins ( 1967 -- 1982 ) , Ian McLagan ( 1978 -- 1981 ) , Billy Preston ( through the mid-1970s ) and Chuck Leavell (
1982 -- present ) . The band was first led by Brian Jones , but after developing into the band 's songwriters , Jagger and Richards assumed leadership when
Jones was dealing with personal troubles and legal issues .
</item 3>

<item 4>
The Rolling Stones
( 1972 ) Goats Head Soup ( 1973 ) It 's Only Rock ' n Roll ( 1974 ) Black and Blue ( 1976 ) Some Girls ( 1978 ) Emotional Rescue ( 1980 ) Tattoo You ( 1981 )
Undercover ( 1983 ) Dirty Work ( 1986 ) Steel Wheels ( 1989 ) Voodoo Lounge ( 1994 ) Bridges to Babylon ( 1997 ) A Bigger Bang ( 2005 ) Blue & Lonesome ( 2016 )
See also ( edit ) The Rolling Stones portal Book : The Rolling Stones The Rolling Stones Museum List of highest - grossing concert tours Notes ( edit ) Jump up
^ Mick Avory himself has categorically denied `` on many occasions '' that he played with the Rollin ' Stones that night . In fact he only rehearsed twice with
them in the Bricklayers Arms pub , before they became known as the Rollin ' Stones . Jump up ^ Wyman 's book Rolling With The Stones incorrectly states the band
played the Alcove club that night . Jump up ^ The comma in the title of the song was later dropped .
</item 4>

<item 5>
The Rolling Stones
By 1963 they were finding their musical stride as well as popularity , and in 1964 two unscientific opinion polls rated them as Britain 's most popular group ,
even outranking the Beatles . The name of the band was changed shortly after their first gig to `` The Rolling Stones '' . The group 's then acting manager
Giorgio Gomelsky secured a Sunday afternoon residency at the Crawdaddy Club in Richmond in February 1963 , which , Gomelsky claimed , triggered an ``
international renaissance for the blues '' . In May 1963 , The Rolling Stones signed Andrew Loog Oldham as their manager ; he was a former publicist who had
been directed to the band by his previous clients , the Beatles . Because Oldham was only nineteen and had not reached the age of majority -- he was also
younger than anyone in the band -- he could not get an agent 's licence nor sign any contracts without his mother also signing . By necessity he joined with
booking agent Eric Easton in order to secure record financing and assistance booking venues . Gomelsky , who had no written agreement with the band , was not
consulted .
</item 5>

<item 6>
The excerpt lists reference links for The Rolling Stones, including their official site, Britannica, Rock & Roll Hall of Fame, and music databases. It names
band members and former members, video releases from *Let’s Spend the Night Together* (1983) through *The Biggest Bang* (2007) and *Ladies and Gentlemen*
(2010), plus related Jagger and Keith Richards projects, songs, bands, family connections, and species named for Jagger.
</item 6>

<item 7>
The Rolling Stones
Musical development ( edit ) See also : Instruments played by the Rolling Stones A copy of `` Micawber '' , Keith Richards ' signature Telecaster model , in the
Fender Guitar Factory Museum The Rolling Stones have assimilated various musical genres into their own collective sound . Throughout the band 's career , their
musical contributions have been marked by a continual reference and reliance on musical styles including blues , psychedelia , R&B , country , folk , reggae ,
dance , and world music , exemplified by Jones ' collaboration with the Master Musicians of Jajouka , as well as traditional English styles that use stringed
instrumentation like harps . Brian Jones experimented with the use of non-traditional instruments such as the sitar and slide guitar in their early days . The
group started out covering early rock ' n ' roll and blues songs , and have never stopped playing live or recording cover songs . Jagger and Richards shared an
admiration of Jimmy Reed , Muddy Waters , Howlin ' Wolf , and Little Walter , which influenced Brian Jones , of whom Richards says , `` He was more into T -
Bone Walker and jazz blues stuff .
</item 7>

<item 8>
The excerpt lists Rolling Stones personnel and early discography. Early members included bassists Dick Taylor, Ricky Fenson and Colin Golding, and drummers Tony
Chapman and Carlo Little (1962–63). Long-serving touring members include Chuck Leavell (keyboards, 1982–present), Bernard Fowler (vocals/percussion,
1989–present), Darryl Jones (bass, 1993–present), and saxophonists Tim Ries and Karl D
</item 8>

<item 9>
The Rolling Stones
bass guitar , vocals ( 1962 -- present ) Charlie Watts -- drums , percussion ( 1963 -- present ) Ronnie Wood -- lead and rhythm guitar , bass guitar , backing
vocals ( 1975 -- present ) Former members Brian Jones -- rhythm guitar , harmonica , keyboards , piano , backing vocals ( 1962 -- 1969 ; died 1969 ) Ian Stewart
-- keyboards , piano ( 1962 -- 1963 ; touring 1969 , 1975 -- 1976 , 1978 , 1981 -- 1982 ; died 1985 ) Mick Taylor -- lead guitar , bass guitar , backing vocals
( 1969 -- 1974 ; guest 1981 , 2012 -- 2014 ) Bill Wyman -- bass guitar , keyboards , piano , backing vocals ( 1962 -- 1993 ;
</item 9>

<item 10>
The Rolling Stones are an English rock band formed in London in 1962 and active ever since. The original lineup included Brian Jones, Mick Jagger, Keith
Richards, Bill Wyman, Charlie Watts and pianist Ian Stewart; Ronnie Wood later joined. Jones reportedly named the group after a Muddy Waters song. Their first
billed performance was at London’s Marquee Club on 12 July 1962. Starting with blues and early rock ’n’ roll covers, they developed a sound drawing on
</item 10>

<item 11>
Mick Jagger and Keith Richards, childhood friends from Dartford, helped form the Rolling Stones, who gained momentum in 1963 through a Crawdaddy Club residency
and became Britain’s most popular group in 1964. Manager Andrew Loog Oldham cultivated their rebellious image; Ian Stewart left the official lineup but remained
a touring musician. Decca signed them on favourable terms. Their later history included changing fortunes, commercial peaks, turmoil, a major comeback,
record-breaking tours, and
</item 11>

<item 12>
The Rolling Stones
The Rolling Stones - wikipedia The Rolling Stones Jump to : navigation , search `` Rolling Stones '' redirects here . For other uses , see Rolling Stones (
disambiguation ) . For the magazine , see Rolling Stone . The Rolling Stones The Rolling Stones performing at Summerfest in Milwaukee in 2015 . Left to right :
Charlie Watts , Ronnie Wood , Mick Jagger and Keith Richards Background information Origin London , England Genres Rock blues Years active 1962 -- present
Labels Decca London Rolling Stones Virgin ABKCO Interscope Polydor Associated acts The New Barbarians Billy Preston Faces The Pretty Things John Mayall & the
Bluesbreakers Bill Wyman 's Rhythm Kings Website rollingstones.com Members Mick Jagger Keith Richards Charlie Watts Ronnie Wood Past members Brian Jones Ian
Stewart Dick Taylor Bill Wyman Mick Taylor The Rolling Stones are an English rock band formed in London , England in 1962 . The first stable line - up consisted
of Brian Jones ( guitar , harmonica ) , Mick Jagger ( lead vocals ) , Keith Richards ( guitar , backing vocals ) , Bill Wyman ( bass ) , Charlie Watts ( drums )
, and Ian Stewart ( piano ) .
</item 12>

<item 13>
A bibliography of sources on the Rolling Stones and their members, including works by Nathan and Gedutis (2001), Neill (2015), Nelson (2010), Norman (2001),
Oldham (2000), Patell (2011), Paytress (2003), Perone (2012), Richards (2010), and Sandford (1999). It also cites *The Rolling Stones Album Guide* and pages
695–699 of a Fireside publication.
</item 13>

<item 14>
The Rolling Stones’ listed members include an unnamed member on bass and vocals (1962–present), Charlie Watts on drums and percussion (1963–present), and Ronnie
Wood on guitars, bass, and backing vocals (1975–present). Former members include Brian Jones, Ian Stewart, Mick Taylor, and Bill Wyman, whose listed tenure was
1962–1993.
</item 14>

<item 15>
A bibliography of Rolling Stones-related sources, including setlists, the addition of backing vocalist Sasha Allen, and profiles or obituaries of sidemen Bobby
Keys, Jim Price, Billy Preston, Nicky Hopkins, Ernie Watts, and Ian McLagan. It also cites an article about the band’s reputation as the world’s greatest
rock-and-roll group. Most sources were accessed in August 2017.
</item 15>

<item 16>
The Rolling Stones
Gomelsky , who had no written agreement with the band , was not consulted . Initially , Oldham tried to apply the strategy used by Brian Epstein , the Beatles '
manager : making the band members wear suits . Later , he changed his mind and imagined a band which contrasted with the Beatles , featuring unmatched clothing
, long hair , an unclean appearance . He later said he wanted to make the Stones `` a raunchy , gamy , unpredictable bunch of undesirables '' and to ``
establish that the Stones were threatening , uncouth and animalistic '' . Stewart left the official line - up , but remained road manager and touring
keyboardist . On Stewart 's decision , Oldham later said `` Well , he just does n't look the part , and six is too many for ( fans ) to remember the faces in
the picture . '' Later , Oldham reduced the ages of the band members in publicity to make them appear as teenagers . Decca Records , which had declined to enter
into a deal with the Beatles , gave the Rolling Stones a recording contract with favourable terms .
</item 16>

<item 17>
Formed in 1962, the Rolling Stones have endured internal conflicts and released 30 studio albums, 13 live albums, and 109 singles. Ranked the fourth bestselling
group, they helped reshape popular music and its business model, with “(I Can’t Get No) Satisfaction” among their signature songs. Mick Jagger became a model
for rock frontmen. The band earned numerous awards and three times had the highest-grossing concert tour. Their first concert was at London’s Marquee
</item 17>

<item 18>
The Rolling Stones are an English blues-rock band formed in 1962 and associated with the British Invasion and 1960s counterculture. The excerpt also lists
related titles, including *Hail! Rock ’n’ Roll*, *Wingless Angels*, Bill Wyman’s solo albums *Monkey Grip*, *Green Ice* and *Back to Basics*, and the songs “In
Another Land” and “(Si Si) Je Suis un Rock Star.” It includes numerous library and music
</item 18>

<item 19>
Formed in London in 1962, the Rolling Stones grew from blues and R&B covers into a defining, rebellious rock band led by Mick Jagger and Keith Richards. After a
brief psychedelic phase, they made acclaimed blues-rooted albums including *Beggars Banquet*, *Let It Bleed*, *Sticky Fingers* and *Exile on Main St.* Lineup
changes included Brian Jones’s replacement by Mick Taylor, Ronnie Wood’s arrival and Bill Wyman’s departure.
</item 19>

<item 20>
The Rolling Stones
The group sent a tape of their best recordings to Korner , who was favourably impressed . On 7 April , Korner visited Ealing Jazz Club , where they met the
members of Blues Incorporated , who included the slide guitarist Brian Jones , the keyboardist Ian Stewart and the drummer Charlie Watts . After a meeting with
Korner , Jagger and Richards started jamming with the group . Jones , no longer in a band , advertised for bandmates in Jazz Weekly , while Stewart found them a
practice space ; together they decided to start a band playing Chicago blues . Soon after , Jagger , Taylor and Richards left Blues Incorporated to join Jones
and Stewart . At the first rehearsal were also the guitarist Geoff Bradford and the vocalist Brian Knight , both of whom decided not to join the band , citing
objections to playing the Chuck Berry and Bo Diddley songs preferred by Jagger and Richards . In June 1962 the line - up of Jagger , Richards , Jones , Stewart
and Taylor was completed with the addition of the drummer Tony Chapman . According to Richards , Jones named the band during a phone call to Jazz News .
</item 20>
=== END ITEM id=134c39c0b4a427f9 ===
