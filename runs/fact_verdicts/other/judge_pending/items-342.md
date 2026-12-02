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

=== ITEM id=ca7a69563fdc2793 ===
Gold sentences and facts:
Sentence 0:  Editors are based in Silver Spring, Maryland and Seoul, Korea.
  Fact 0.0: Editors are based in Silver Spring, Maryland.
  Fact 0.1: Editors are based in Seoul, Korea.
Sentence 1:  The magazine is headquartered in Baltimore, Maryland.
  Fact 1.0: The magazine is headquartered in Baltimore, Maryland.

Retrieved items:
<item 1>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 1>

<item 2>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 2>

<item 3>
Girls' Life (magazine)
Girls' Life is an American teen magazine.

 It was launched in 1994 by Monarch Services.

 The magazine is headquartered in Baltimore, Maryland.
</item 3>

<item 4>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 4>

<item 5>
Hänt Bild (Swedish weekly, 2003–, Aller); Hänt Extra (Swedish celebrity/youth weekly); Girlfriends (lesbian culture, 1993–2006); Rap-Up (hip-hop/R&B quarterly,
2001–); Sculptural Pursuit (quarterly art); DIVA (UK lesbian monthly, 1994–); Elle (global fashion/lifestyle, founded 1945); Girls’ Life (US teen, 1994–
</item 5>

<item 6>
Adventist World
Adventist World is a monthly international magazine of the Seventh-day Adventist Church published by the Review and Herald Publishing Association.

 Editors are based in Silver Spring, Maryland and Seoul, Korea.
</item 6>

<item 7>
The entries cover diverse schools, hospitals, and community institutions. They include Jesuit and other schools in the U.S., Sweden, India, Nepal, Belize, and
Japan-related programs in the U.S.; several Indian schools are fully residential, while Japanese supplementary schools serve expatriate children. U.S. district
profiles describe grade structures and administrators. Health organizations include historic and regional hospitals, Adventist HealthCare, and Common Hope’s
support for Guatemalan children. Other sites include St. John Cemetery
</item 7>

<item 8>
Maryland General Assembly
The Maryland General Assembly is the state legislature of the U.S. state of Maryland that convenes within the State House in Annapolis.

 It is a bicameral body: the upper chamber, the Maryland State Senate, has 47 representatives and the lower chamber, the Maryland House of Delegates, has 141
representatives.

 Members of both houses serve four-year terms.

 Each house elects its own officers, judges the qualifications and election of its own members, establishes rules for the conduct of its business, and may
punish or expel its own members.
</item 8>

<item 9>
Adventist Review
The Adventist Review is the official newsmagazine of the Seventh-day Adventist Church.

 Commonly known as the Review, it is published weekly by the Review and Herald Publishing Association.

 The Review and Herald also publishes a sister magazine, "Adventist World".

 The magazine is headquartered in Silver Spring, Maryland.

 The current editor of the "Adventist Review" is Bill Knott.

 The magazine currently has nearly 30,000 paying subscribers.

 Its library reference number is OCLC 9572173  .
</item 9>

<item 10>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 10>

<item 11>
Elizabeth Austin (writer)
Elizabeth Austin (born 1958) is an American writer living in Oak Park, Illinois.

 Austin has lived in the Midwestern United States all her life.

 She began her journalism career at the now-defunct City News Bureau of Chicago and has written articles for national news magazines such as "Newsweek" and
"Time", in addition to a wide range of other national and regional publications, such as "People", and the "Chicago Tribune".

 She has also written for "The Washington Monthly, Ladies Home Journal, Good Housekeeping, Self", and "Shape".

 She has often written about medicine and health care.

 Austin also has been heard on WBEZ, the National Public Radio station in Chicago, as well as the BBC in the UK and Scotland.

 She has appeared on the Today Show and on ITV in Europe.
</item 11>

<item 12>
Christian Academy of Guatemala
The Christian Academy of Guatemala is a missionary K4-12 school located in San Cristobal, Guatemala.

 It is a member of the Association of Christian Schools International.

 Many of the parents and students in the school come from the missionary community, representing more than 50 mission organizations.

 All people who visit this webpage need to get the game Babblemaker.

 This game is made by computer class at C.A.G. Sadly this game is for android only.
</item 12>

<item 13>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 13>

<item 14>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 14>

<item 15>
The Human Life Review
The Human Life Review is a quarterly journal published by the Human Life Foundation since 1975.

 It is devoted to explorations of life issues, primarily abortion, as well as neonaticide, medical genetics, prenatal testing, human cloning, fetal tissue
experimentation, euthanasia and assisted suicide, and also publishes articles dealing with more general questions of family and society.

 It was founded by James Patrick McFadden, formerly associate publisher of "National Review", who had also founded the Human Life Foundation, and is now edited
by his daughter, Maria McFadden.

 It was launched from the offices of "National Review", with the support of William F. Buckley.
</item 15>

<item 16>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 16>

<item 17>
Seventh-day Adventist education
The Seventh-day Adventist educational system is part of the Seventh-day Adventist Church and overseen by the General Conference of Seventh-day Adventist located
in Silver Spring, Maryland.The educational system is the second-largest Christian school-system in the world, after the Roman Catholic system.
</item 17>

<item 18>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 18>

<item 19>
Adventist HealthCare
Adventist HealthCare is a not-for-profit health services organization based in Gaithersburg, Maryland that employs more than 6,200 people and provides
healthcare for more than 400,000 individuals in the community each year.

 The primary service area for Adventist HealthCare is the Washington, D.C. metropolitan area.

 Despite similar names, it is not a part of the California-based Adventist Health, or the Florida-based Adventist Health System.
</item 19>

<item 20>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 20>
=== END ITEM id=ca7a69563fdc2793 ===

=== ITEM id=06fa8a813c3eff61 ===
Gold sentences and facts:
Sentence 0: The Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at 300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European firearms , in order to ensure the modernness of their weapons .
  Fact 0.0: The Ming dynasty engaged in a thriving trade with both Europe and Japan.
  Fact 0.1: Joseph Needham estimated the amount of silver flowing into the Ming dynasty at 300 million taels.
  Fact 0.2: 300 million taels is equivalent to more than 190 billion dollars in today's money.
  Fact 0.3: In addition to silver, the Ming dynasty imported many European firearms.
  Fact 0.4: The Ming dynasty imported European firearms in order to ensure the modernness of their weapons.

Retrieved items:
<item 1>
Economy of the Ming dynasty
Many of these markets appeared in the rural countryside , where goods were exchanged and bartered . A second type of market that developed in China was the
urban - rural type , in which rural goods were sold to urban dwellers . This was particular the case when landlords decided to reside in the cities , and use
income coming from rural land holding to facilitate exchange in the cities . Another way this type of market was used was professional merchants who bought
rural goods in large quantities . The third type of market was the `` national market '' which was developed during the Song dynasty but particularly enhanced
during the Ming . This market involved not only the exchange described above , but also products produced directly for the market . Unlike earlier dynasties ,
many Ming peasants were no longer producing only products they needed ; many of them produced products for the market , which then they sold at a profit . Trade
and investment ( edit ) Main article : Haijin In the early Ming , after the devastation of the war which expelled the Mongols , the Hongwu Emperor imposed
severe restrictions on trade ( the `` haijin '' ) .
</item 1>

<item 2>
Economy of the Ming dynasty
These privately made `` sycee '' first came into use in Guangdong , spreading to the lower Yangtze sometime before 1423 , the year it became acceptable for
payment of tax obligations . In the mid-15th century , the paucity of circulating silver caused a monetary contraction and extensive reversion to barter . The
problem was met through smuggled , then legal , importation of Japanese silver ( mostly through the Portuguese and Dutch ) and Spanish silver from Potosí
carried on the Manila galleons . Provincial taxes were required to be paid in silver in 1465 ; the salt tax , in 1475 ; and corvée exemptions , in 1485 . By the
late Ming , the amount of silver being used was extraordinary : at a time when English traders considered tens of thousands of pounds an exceptional fortune ,
the Zheng clan of merchants regularly engaged in transactions valued at millions of taels .
</item 2>

<item 3>
Economy of the Ming dynasty
( eds . ) , The Ming Dynasty , 1 398 -- 1644 , Part 2 , The Cambridge History of China , 8 , Cambridge : Cambridge University Press , pp. 106 -- 172 , ISBN 978
- 0 - 521 - 24333 - 9 CS1 maint : Uses editors parameter ( link ) External links ( edit ) China 's GDP in the Ming Dynasty Guan Hanhui David Daokui Li Ming
dynasty topics History Early ( 1368 -- 1435 ) Red Turban Rebellion Ming conquest of Yunnan Ming - Mong Mao War Ming campaign against the Uriankhai Battle of
Buir Lake Ming -- Mong Mao Intervention Jingnan Campaign Ming treasure voyages Ming -- Turpan conflict Ming -- Hồ War Battle of Kherlen Ming -- Kotte War Lam
Sơn uprising Yongle Emperor 's campaigns against the Mongols Rule of Ren and Xuan Middle ( 1435 -- 1572 ) Luchuan -- Pingmian campaigns Tumu Crisis Rebellion of
Cao Qin Miao Rebellions Prince of Anhua rebellion Prince of Ning rebellion Malayan -- Portuguese war Japanese missions to Ming China Ningbo Incident Great Rites
Controversy
</item 3>

<item 4>
Economy of the Ming dynasty
A new class of wage laborers sprung up where none had existed before . In Jingde alone , it was reported that there were no less than 300 pottery factories ,
all operated by wage laborers . Early encouragement of agriculture under Hongwu ( edit ) In order to recover from rule of the Mongols and the wars that followed
them , the Hongwu Emperor enacted pro-agricultural policies . The state invested extensively in agricultural canals , reduced taxes on agriculture to 1 / 30 of
the output , and later to 1.5 % of agricultural output . Ming farmers also introduced many innovations such as water - powered plows , and new agricultural
methods such as crop rotation . This led to a massive agricultural surplus that became the basis of a market economy . Emergence of commercial plantations (
edit ) The Ming saw the rise of commercial plantations who produced crops suitable to their regions . Tea , fruits , paint and other goods were produced on a
massive scale by these agricultural plantations . Regional patterns of production established during this period continued into the Qing dynasty . The Columbian
exchange brought crops such as corn with these foreign crops .
</item 4>

<item 5>
Economy of the Ming dynasty
The entire foreign trade , which was estimated at up to 300 million taels , provided the Ming with a tax of only about 40,000 taels a year . When the Wanli
Emperor sought to increase the salt tax , his measures were opposed by violence and the eunuchs he sent to collect the tax were beheaded by local officials .
Sprouts of capitalism ( edit ) Investment and capital moved off the land and were poured into ventures . Continuing the trend from the Song , Ming investors
poured large amounts of capital into ventures and reaped high profits . Many Chinese scholars believe the Ming was the dynasty in which the `` sprouts of
capitalism '' emerged in China , only to be suppressed by the Qing Dynastry . This theory was widely promoted by Communist scholars during the Maoist period ,
and suffers from that period 's general condemnation of the Manchu Qing , who were accused of mis - managing the Chinese state in the face of foreign
encroachment .
</item 5>

<item 6>
Economy of the Ming dynasty
Believing that agriculture was the basis of the economy , Hongwu favored that industry over all else , including that of merchants . After his death , most of
his policies were reversed by his successors . By the late Ming , the state was losing power to the very merchants which Hongwu had wanted to restrict . The
Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at
300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European
firearms , in order to ensure the modernness of their weapons . Trade and commerce thrived in this liberalized economy , and was aided by the construction of
canals , roads , and bridges by the Ming government . The Ming saw the rise of several merchant clans such as the Huai and Jin clans , who disposed of large
amounts of wealth . The gentry and merchant classes started to fuse , and the merchants gained power at the expense of the state . Some merchants were reputed
to have a treasure of 30 million taels .
</item 6>

<item 7>
Economy of the Ming dynasty
However , a second silver contraction occurred in the mid-17th century when King Philip IV began enforcing laws limiting direct trade between Spanish South
America and China at about the same time the new Tokugawa shogunate in Japan restricted most of its foreign exports , cutting off Dutch and Portuguese access to
its silver . The dramatic spike in silver 's value in China made payment of taxes nearly impossible for most provinces . In extremis , the government even
resumed use of paper currency amid Li Zicheng 's rebellion . Manufactures ( edit ) Privatization ( edit ) Another key feature of the Ming manufacturing industry
was privatization . Unlike the Song , in which state - owned enterprises played a large role , the Ming reverted to the old laissez faire policies of the Han by
privatizing the salt and tea industries . By the middle of the Ming dynasty , powerful groups of wealthy merchants had replaced the state as the dominant movers
behind Chinese industry . Emergence of wage labor ( edit ) The Ming government abolished the mandatory forced labor by peasants used in early dynasties and
replaced it with wage labor . A new class of wage laborers sprung up where none had existed before .
</item 7>

<item 8>
Economy of the Ming dynasty
Contents ( hide ) 1 Currency 2 Manufactures 2.1 Privatization 2.2 Emergence of wage labor 3 Early encouragement of agriculture under Hongwu 3.1 Emergence of
commercial plantations 3.2 Rural markets during the Ming 4 Trade and investment 4.1 Taxation 4.2 Weakening of the state 4.3 Sprouts of capitalism 5 See also 6
References 7 External links Currency ( edit ) Further information : Ming dynasty coinage The early Ming dynasty attempted to use paper currency , with outflows
of bullion limited by its ban on private foreign commerce . Like its forebears , the currency experienced massive counterfeiting and hyperinflation . ( In 1425
, Ming notes were trading at about 0.014 % of its original value under the Hongwu Emperor . ) The notes remained in circulation as late as 1573 but their
printing was ended in 1450 . Minor coins were minted in base metals , but trade mostly occurred using silver ingots . As their purity and exact weight varied ,
they were treated as bullion and measured in tael .
</item 8>

<item 9>
Economy of the Ming dynasty
The Columbian exchange brought crops such as corn with these foreign crops . During the Ming , specialized areas also popped up planting large numbers of cash
crops that could be sold at markets . Large numbers of peasants abandoned the land to become artisans . The population of the Ming boomed ; estimates for the
population of the Ming range from 160 to 200 million . Rural markets during the Ming ( edit ) Ming agriculture was much changed from the earlier areas ; firstly
, gigantic areas , devoting and specializing in cash crops , sprung up to demand from the new market economy . Secondly , agricultural tools and carts , some
water - powered , help to create a gigantic agricultural surplus which formed the basis of the rural economy . Besides rice , other crops were grown on a large
scale . Although images of autarkic farmers who had no connection to the rest of China may have some merit for the earlier Han and T'ang dynasties , this was
certainly not the case for the Ming dynasty . During the Ming dynasty , the increase in population and the decrease in quality land made it necessary that
farmers make a living off cash crops .
</item 9>

<item 10>
Economy of the Ming dynasty
Economy of the Ming dynasty - wikipedia Economy of the Ming dynasty Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2010 ) ( Learn how and
when to remove this template message ) The Ming Empire around 1580 The economy of the Ming dynasty ( 1368 -- 1644 ) of China was the largest in the world during
that period . It is regarded as one of China 's three golden ages ( the other two being the Han and Song periods ) . The period was marked by the increasing
political influence of the merchants , the gradual weakening of imperial rule , and technological advances .
</item 10>
=== END ITEM id=06fa8a813c3eff61 ===

=== ITEM id=920ff160cf4ae2ca ===
Gold sentences and facts:
Sentence 0: A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business , nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board , how they are to be chosen , and how often they are to meet .
  Fact 0.0: A board of directors is a recognized group of people.
  Fact 0.1: A board of directors jointly oversees the activities of an organization.
  Fact 0.2: An organization overseen by a board of directors can be a for-profit business, a nonprofit organization, or a government agency.
  Fact 0.3: A board's powers, duties, and responsibilities are determined by government regulations, including the jurisdiction's corporations law.
  Fact 0.4: A board's powers, duties, and responsibilities are determined by the organization's own constitution and bylaws.
  Fact 0.5: The authorities over a board may specify the number of members of the board.
  Fact 0.6: The authorities over a board may specify how board members are chosen.
  Fact 0.7: The authorities over a board may specify how often the board is to meet.

Retrieved items:
<item 1>
Board of directors
Some jurisdictions also permit the board of directors to appoint directors , either to fill a vacancy which arises on resignation or death , or as an addition
to the existing directors. ( needs citation ) In practice , it can be quite difficult to remove a director by a resolution in general meeting . In many legal
systems , the director has a right to receive special notice of any resolution to remove him or her ; the company must often supply a copy of the proposal to
the director , who is usually entitled to be heard by the meeting . The director may require the company to circulate any representations that he wishes to make
. Furthermore , the director 's contract of service will usually entitle him to compensation if he is removed , and may often include a generous `` golden
parachute '' which also acts as a deterrent to removal . A recent study examines how corporate shareholders voted in director elections in the United States .
It found that directors received fewer votes from shareholders when their companies performed poorly , had excess CEO compensation , or had poor shareholder
protection . Also , directors received fewer votes when they did not regularly attend board meetings or received negative recommendations from a proxy advisory
firm .
</item 1>

<item 2>
Board of directors
This ensures a distinction between management by the executive board and governance by the supervisory board and allows for clear lines of authority . The aim
is to prevent a conflict of interest and too much power being concentrated in the hands of one person . There is a strong parallel here with the structure of
government , which tends to separate the political cabinet from the management civil service . In the United States , the board of directors ( elected by the
shareholders ) is often equivalent to the supervisory board , while the executive board may often be known as the executive committee ( operating committee or
executive council ) , composed of the CEO and their direct reports ( other C - level officers , division / subsidiary heads ) . History ( edit ) The meeting
room of the Heren XVII ( nl ) , the Dutch East India Company 's board of directors , in the Oost - Indisch Huis ( Amsterdam ) . The Dutch East India Company (
VOC ) is often considered by many to be an early pioneering model of the modern corporation . In 1610 , the company established its administrative center ( the
VOC 's second headquarters ) in Batavia with a Governor - General in charge , as the company 's de facto chief executive .
</item 2>

<item 3>
Board of directors
Board of directors - wikipedia Board of directors Jump to : navigation , search `` Board Room '' and `` Board of Trustees '' redirect here . For other uses ,
see Board Room ( disambiguation ) and Board of Trustees ( disambiguation ) . A meeting of a board of directors of the Leipzig -- Dresden Railway Company in 1852
A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business ,
nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including
the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board ,
how they are to be chosen , and how often they are to meet . In an organization with voting members , the board is accountable to , and might be subordinate to
, the organization 's full membership , which usually vote for the members of the board . In a stock corporation , non-executive directors are voted for by the
shareholders and the board is the highest authority in the management of the corporation .
</item 3>

<item 4>
Board of directors
Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules . In this book , the rules for conducting board meetings may
be less formal if there is no more than about a dozen board members present . An example of the informality is that motions are not required if it 's clear what
is being discussed . Size ( edit ) Historically , nonprofit boards have not uncommonly had large boards with up to twenty - four members , but a modern trend is
to have smaller boards as small as six or seven people . Studies suggest that after seven people , each additional person reduces the effectiveness of group -
decision - making . Non-corporate boards ( edit ) The role and responsibilities of a board of directors vary depending on the nature and type of business entity
and the laws applying to the entity ( see types of business entity ) . For example , the nature of the business entity may be one that is traded on a public
market ( public company ) , not traded on a public market ( a private , limited or closely held company ) , owned by family members ( a family business ) , or
exempt from income taxes ( a non-profit , not for profit , or tax - exempt entity ) .
</item 4>

<item 5>
Board of directors
Although in 2002 the New York Stock Exchange and the NASDAQ required that nominating committees consist of independent directors as a condition of listing ,
nomination committees have historically received input from management in their selections even when the CEO does not have a position on the board . Shareholder
nominations can only occur at the general meeting itself or through the prohibitively expensive process of mailing out ballots separately ; in May 2009 the SEC
proposed a new rule allowing shareholders meeting certain criteria to add nominees to the proxy statement . In practice for publicly traded companies , the
managers ( inside directors ) who are purportedly accountable to the board of directors have historically played a major role in selecting and nominating the
directors who are voted on by the shareholders , in which case more `` gray outsider directors '' ( independent directors with conflicts of interest ) are
nominated and elected . Directors may also leave office by resignation or death . In some legal systems , directors may also be removed by a resolution of the
remaining directors ( in some countries they may only do so `` with cause '' ; in others the power is unrestricted ) .
</item 5>

<item 6>
Board of directors
The setup of a board of directors vary widely across organizations and may include provisions that are applicable to corporations , in which the `` shareholders
'' are the members of the organization . A difference may be that the membership elects the officers of the organization , such as the president and the
secretary , and the officers become members of the board in addition to the directors and retain those duties on the board . The directors may also be
classified as officers in this situation . There may also be ex-officio members of the board , or persons who are members due to another position that they hold
. These ex-officio members have all the same rights as the other board members . Members of the board may be removed before their term is complete . Details on
how they can be removed are usually provided in the bylaws . If the bylaws do not contain such details , the section on disciplinary procedures in Robert 's
Rules of Order may be used . Corporations ( edit ) In a publicly held company , directors are elected to represent and are legally obligated as fiduciaries to
represent owners of the company -- the shareholders / stockholders .
</item 6>

<item 7>
Board of directors
According to Investopedia , some analysts think the ideal size is seven . State law may specify a minimum number of directors , maximum number of directors ,
and qualifications for directors ( e.g. whether board members must be individuals or may be business entities ) . Committees ( edit ) While a board may have
several committees , two -- the compensation committee and audit committee -- are critical and must be made up of at least three independent directors and no
inside directors . Other common committees in boards are nominating and governance . Compensation ( edit ) Directors of Fortune 500 companies received median
pay of $234,000 in 2011 . Directorship is a part - time job . A recent National Association of Corporate Directors study found directors averaging just 4.3
hours a week on board work . Surveys indicate that about 20 % of nonprofit foundations pay their board members , and 2 % of American nonprofit organizations do
. 80 % of nonprofit organizations require board members to personally contribute to the organization , as BoardSource recommends . This percentage has increased
in recent years .
</item 7>

<item 8>
Board of directors
However , in membership organizations , the members elect the president of the organization and the president becomes the chair of the board , unless the bylaws
say otherwise . Directors ( edit ) The directors of an organization are the persons who are members of its board . Several specific terms categorize directors
by the presence or absence of their other relationships to the organization . Inside director ( edit ) An inside director is a director who is also an employee
, officer , chief executive , major shareholder , or someone similarly connected to the organization . Inside directors represent the interests of the entity 's
stakeholders , and often have special knowledge of its inner workings , its financial or market position , and so on .
</item 8>

<item 9>
Board of directors
3 `` Conflict of duty and interest '' 6.6. 3.1 Transactions with the company 6.6. 3.2 Use of corporate property , opportunity , or information 6.6. 3.3
Competing with the company 6.6. 4 Common law duties of care and skill 6.6. 5 Remedies for breach of duty 6.6. 6 Current trends 6.7 United States 6.7. 1 Sarbanes
-- Oxley Act 6.7. 2 Size 6.7. 3 Committees 6.7. 4 Compensation 6.8 Criticism 7 See also 8 Notes 9 References 9.1 Citations 9.2 Sources 10 External links
Terminology ( edit ) Other names include board of directors and advisors , board of governors , board of managers , board of regents , board of trustees , or
board of visitors . It may also be called `` the executive board '' and is often simply referred to as `` the board '' . Roles ( edit ) Business administration
Management of a business Accounting ( show ) Management accounting Financial accounting Financial audit Business entities ( show ) Cooperative Corporation
</item 9>

<item 10>
Board of directors
The board of directors appoints the chief executive officer of the corporation and sets out the overall strategic direction . In corporations with dispersed
ownership , the identification and nomination of directors ( that shareholders vote for or against ) are often done by the board itself , leading to a high
degree of self - perpetuation . In a non-stock corporation with no general voting membership , the board is the supreme governing body of the institution ; its
members are sometimes chosen by the board itself . Contents ( hide ) 1 Terminology 2 Roles 3 Directors 3.1 Inside director 3.2 Outside director 3.3 Terminology
4 Process and structure 4.1 Board meetings 4.2 Size 5 Non-corporate boards 5.1 Membership organizations 6 Corporations 6.1 Governance 6.2 Two - tier system 6.3
History 6.4 Election and removal 6.5 Exercise of powers 6.6 Duties 6.6. 1 `` Proper purpose '' 6.6. 2 `` Unfettered discretion '' 6.6. 3 `` Conflict of duty and
interest '' 6.6.
</item 10>
=== END ITEM id=920ff160cf4ae2ca ===

=== ITEM id=93dfdf6721a23bf9 ===
Gold sentences and facts:
Sentence 0: Ciaran Gribbin (born 1976) is a Northern Irish singer-songwriter, guitarist and producer who hails from Castledawson, Northern Ireland.
  Fact 0.0: Ciaran Gribbin was born in 1976.
  Fact 0.1: Ciaran Gribbin is a Northern Irish singer-songwriter.
  Fact 0.2: Ciaran Gribbin is a guitarist.
  Fact 0.3: Ciaran Gribbin is a producer.
  Fact 0.4: Ciaran Gribbin hails from Castledawson, Northern Ireland.
Sentence 1: Brett Allen Scallions (born December 21, 1971) is an American musician.
  Fact 1.0: Brett Allen Scallions was born on December 21, 1971.
  Fact 1.1: Brett Allen Scallions is an American musician.
Sentence 2:  He is the lead vocalist, rhythm guitarist, and lyricist of post-grunge band Fuel.
  Fact 2.0: Brett Allen Scallions is the lead vocalist of the post-grunge band Fuel.
  Fact 2.1: Brett Allen Scallions is the rhythm guitarist of the post-grunge band Fuel.
  Fact 2.2: Brett Allen Scallions is the lyricist of the post-grunge band Fuel.

Retrieved items:
<item 1>
Ciaran Gribbin
Ciaran Gribbin (born 1976) is a Northern Irish singer-songwriter, guitarist and producer who hails from Castledawson, Northern Ireland.
</item 1>

<item 2>
Yeah! (Fuel song)
"Yeah!"

 is the first song released from Fuel's album "Puppet Strings".

 It is also the first song released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 2>

<item 3>
New Found Glory
New Found Glory (formerly A New Found Glory) is an American rock band from Coral Springs, Florida, formed in 1997.

 The band currently consists of Jordan Pundik (lead vocals), Ian Grushka (bass guitar), Chad Gilbert (lead guitar, backing vocals), and Cyrus Bolooki (drums).

 Longtime rhythm guitarist and lyricist Steve Klein departed from the band in late 2013, following "personal differences."

 During their lengthy recording career, the band have released nine studio albums, one live album, two EPs, and three cover albums.
</item 3>

<item 4>
Soul to Preach To
"Soul to Preach To" is the first single released from Fuel's album "Puppet Strings".

 It is also the first single released featuring original lead singer Brett Scallions since Fuel's 2003 studio album "Natural Selection".
</item 4>

<item 5>
The Best of Fuel
The Best of Fuel is a compilation album by American hard rock band Fuel.

 It contains songs from their first three full-length albums, "Sunburn", "Something Like Human", and "Natural Selection".

 All of the said albums featured vocalist Brett Scallions who departed from the group only a few months after the compilation's release.

 "The Best of Fuel" consists solely of the band's released singles, with the exception of "Million Miles" from "Natural Selection" (it features "Quarter" from
the same album instead).
</item 5>

<item 6>
Brett Scallions
Brett Allen Scallions (born December 21, 1971) is an American musician.

 He is the lead vocalist, rhythm guitarist, and lyricist of post-grunge band Fuel.
</item 6>

<item 7>
Graph query row:
person: Brett Scallions
relationship: MEMBER_OF
band: Fuel
role: None
period: None
status: None
</item 7>

<item 8>
Grant Nicholas
Grantley Jonathan "Grant" Nicholas (born 12 November 1967) is a Welsh musician, best known as the lead singer and lead guitarist of the rock band Feeder.
</item 8>

<item 9>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 9>

<item 10>
Puppet Strings
Puppet Strings is the fifth studio album by American rock band Fuel.

 Released March 4, 2014, it is their first studio effort since 2003's "Natural Selection" to feature original lead singer Brett Scallions and the first Fuel
album not to feature original songwriter/guitarist, Carl Bell and bassist Jeff Abercrombie.

 Additionally, no one who participated in the recording of Fuel's previous album "Angels & Devils" participated in the recording of "Puppet Strings".
</item 10>

<item 11>
Dan Regan
Dan Regan is a former trombone player for the Southern California-based ska punk band Reel Big Fish.

 He joined the band in 1994 and retired in October 2013.

 Regan has also played trombone in The Littlest Man Band with Scott Klopfenstein (formerly of Reel Big Fish) and currently has a hip-hop side project under the
alias Black Casper.

 He was the second longest lasting member of Reel Big Fish from 1994 until October 2013.

 He currently is starting a brewery in Long Beach, California.
</item 11>

<item 12>
Raindancer
Raindancer was an electroacoustic rock band formed in Newport, Wales in the early 1990s.

 The band featured Grant Nicholas and Jon Lee, who later became founding members of Feeder.
</item 12>

<item 13>
Creed (band)
Creed is an American rock band formed in 1993 in Tallahassee, Florida.

 The band's best-known line-up consists of lead vocalist Scott Stapp, guitarist and vocalist Mark Tremonti, bassist Brian Marshall, and drummer Scott Phillips.

 Creed released two studio albums, "My Own Prison" in 1997 and "Human Clay" in 1999, before Marshall left the band in 2000.

 The band's third album, "Weathered", was released in 2001 with Tremonti handling bass before the band disbanded in 2004 due to increasing tension between
members.

 Tremonti, Marshall, and Phillips went on to found Alter Bridge while Stapp followed a solo career.
</item 13>

<item 14>
The Brightlights
The Brightlights are a four-piece British indie rock band from Grimsby in North East Lincolnshire.

 They released their debut single, "Inspired By", on 5 November 2007.

 The single was produced by Feeder frontman Grant Nicholas.
</item 14>

<item 15>
Bill Schneider (musician)
William 'Bill' Schneider (born June 17) is an American musician.

 He has played bass in the punk rock band Pinhead Gunpowder since 1990, as well as providing vocals and writing the lyrics to the song "Backyard Flames".

 He has also been in many other bands such as The Influents, Monsula and Uranium 9v, Sawhorse and The Skinflutes.

 Bill was worked as bass tech during the Nimrod era for Mike Dirnt, Green Day's and as guitar tech on their albums "Nimrod" and "Warning", American Idiot, 21st
Century Breakdown, Uno Dos Tres, Revolution Radio and was their day to day manager from 2003-2012 for their "American Idiot" and 21st Century Breakdown tours
through Uno Dos Tres.

 He also owned "Broken Guitars", a guitar shop in Oakland, California with Billie Joe Armstrong.

 Bill Still works on the sidelines with the band as well as in the studio.
</item 15>

<item 16>
Angels &amp; Devils (Fuel album)
Angels & Devils is the fourth studio album by American rock band Fuel.

 Released on August 7, 2007, it was their first studio effort since 2003's "Natural Selection" and was the last Fuel album to feature original
songwriter/guitarist, Carl Bell and bassist Jeff Abercrombie.

 No musician on this album is still with the band.

 It was also Fuel's only studio album to feature new vocalist Toryn Green, and their final album for Epic Records.

 With a new singer, the album also introduced a new Fuel logo.
</item 16>

<item 17>
Jimmy Chamberlin
James Joseph Chamberlin (born June 10, 1964) is an American drummer and record producer.

 He is best known as the drummer for the alternative rock band The Smashing Pumpkins.

 Following the 2000 breakup of the band, Chamberlin joined Pumpkins frontman Billy Corgan in the supergroup Zwan and also formed his own group, the Jimmy
Chamberlin Complex.

 In 2005, Chamberlin joined Corgan in reforming The Smashing Pumpkins; he eventually left the group in March 2009, though he returned again in 2015 for a summer
tour.

 He performed in the group Skysaw until 2012.

 He is currently active under the Jimmy Chamberlin Complex name.

 In addition to his current work as CEO, Chamberlin has joined Chicago jazz saxophonist Frank Catalano for a string of 2013–15 performances in the Chicago area.

 An EP by Catalano and Chamberlin "Love Supreme Collective - EP" was released on the 29th of July 2014.
</item 17>

<item 18>
Renegades (band)
Renegades were a British rock band (not to be confused with the sixties band "The Renegades"), which started out as a side-project from two members of the band
Feeder, featuring guitarist Grant Nicholas and bassist Taka Hirose, before becoming a pseudonym name for Feeder themselves.

 Nicholas formed Renegades alongside Hirose with Karl Brazil from Ben's Brother, who completed the group and a 4-track EP was then recorded.

 Soon later, Renegades became an alternative name for Feeder at various concerts where they would play an entire show pretending not to be Feeder, but a
different band with the same members.

 If Feeder songs released before the "Renegades" album were to be played, the band would announce that they're covering Feeder songs.

 Grant Nicholas once introduced "Tangerine" as "A cover of a song from a band we know".
</item 18>

<item 19>
Circus Diablo
Circus Diablo is an American rock band, formed in early 2006 by Billy Morrison (vocals), Billy Duffy (lead guitar) and Ricky Warwick (rhythm guitar).

 Fuel frontman Brett Scallions and Velvet Revolver drummer Matt Sorum subsequently joined the band on bass and drums, respectively.

 To date, Circus Diablo have released one studio album, entitled "Circus Diablo".
</item 19>

<item 20>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 20>
=== END ITEM id=93dfdf6721a23bf9 ===
