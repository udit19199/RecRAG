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

=== ITEM id=f77b8c1b24d0ab87 ===
Gold sentences and facts:
Sentence 0: Organization of the Petroleum Exporting Countries ( OPEC ) Flag Headquarters Vienna , Austria Official language English Type International cartel Membership 14 states ( May 2017 ) ( show ) Algeria Angola Ecuador Equatorial Guinea Gabon Iran * Iraq * Kuwait * Libya Nigeria Qatar Saudi Arabia * United Arab Emirates Venezuela * * founding member Leaders Secretary General Mohammed Barkindo Establishment Baghdad , Iraq Statute September 1960 In effect January 1961 Currency Indexed as USD per barrel ( US $ / bbl ) Website OPEC.org
  Fact 0.0: The Organization of the Petroleum Exporting Countries (OPEC) has its headquarters in Vienna, Austria.
  Fact 0.1: OPEC's official language is English.
  Fact 0.2: OPEC is an international cartel.
  Fact 0.3: OPEC has 14 member states as of May 2017.
  Fact 0.4: The OPEC member states listed are Algeria, Angola, Ecuador, Equatorial Guinea, Gabon, Iran, Iraq, Kuwait, Libya, Nigeria, Qatar, Saudi Arabia, the United Arab Emirates, and Venezuela.
  Fact 0.5: Iran, Iraq, Kuwait, Saudi Arabia, and Venezuela are marked with an asterisk, which the table defines as founding member.
  Fact 0.6: The OPEC leader is Secretary General Mohammed Barkindo.
  Fact 0.7: OPEC was established in Baghdad, Iraq.
  Fact 0.8: The OPEC statute is dated September 1960 and was in effect from January 1961.
  Fact 0.9: OPEC's prices are indexed as US dollars per barrel (US$/bbl).
  Fact 0.10: OPEC's website is OPEC.org.
Sentence 1: Organization of the Petroleum Exporting Countries ( OPEC , / ˈoʊpɛk / OH - pek , or OPEP in several other languages ) is an intergovernmental organization of 14 nations as of February 2018 , founded in 1960 in Baghdad by the first five members ( Iran , Iraq , Kuwait , Saudi Arabia , and Venezuela ) , and headquartered since 1965 in Vienna , Austria . As of 2016 , the 14 countries accounted for an estimated 44 percent of global oil production and 73 percent of the world 's `` proven '' oil reserves , giving OPEC a major influence on global oil prices that were previously determined by American - dominated multinational oil companies .
  Fact 1.0: OPEC is an intergovernmental organization of 14 nations as of February 2018.
  Fact 1.1: OPEC is pronounced OH-pek (IPA: ˈoʊpɛk), or OPEP in several other languages.
  Fact 1.2: OPEC was founded in 1960 in Baghdad by its first five members: Iran, Iraq, Kuwait, Saudi Arabia, and Venezuela.
  Fact 1.3: OPEC has been headquartered in Vienna, Austria since 1965.
  Fact 1.4: As of 2016, the 14 OPEC countries accounted for an estimated 44 percent of global oil production.
  Fact 1.5: As of 2016, the 14 OPEC countries held an estimated 73 percent of the world's 'proven' oil reserves.
  Fact 1.6: OPEC has a major influence on global oil prices.
  Fact 1.7: Global oil prices were previously determined by American-dominated multinational oil companies.
Sentence 2: Country Region Membership Years Population ( 2016 est . ) Area ( km ) Oil Production ( bbl / day , 2016 ) Proven Reserves ( bbl , 2016 ) Algeria North Africa 1969 -- 40,606,052 2,381,740 1,348,361 12,200,000,000 Angola Southern Africa 2007 -- 28,813,463 1,246,700 1,769,615 8,423,000,000 Ecuador South America 1973 -- 1992 , 2007 -- 16,385,068 283,560 548,421 8,273,000,000 Equatorial Guinea Central Africa 2017 -- 1,221,490 28,051 227,000 1,100,000,000 Gabon Central Africa 1975 -- 1995 , 2016 -- 1,979,786 267,667 210,820 2,000,000,000 Iran Middle East 1960 -- 80,277,428 1,648,000 3,990,956 157,530,000,000 Iraq Middle East 1960 -- 37,202,572 437,072 4,451,516 143,069,000,000 Kuwait Middle East 1960 -- 4,052,584 17,820 2,923,825 101,500,000,000 Libya North Africa 1962 -- 6,293,253 1,759,540 384,686 48,363,000,000 Nigeria West Africa 1971 -- 185,989,640 923,768 1,999,885 37,070,000,000 Qatar Middle East 1961 -- 2,569,804 11,437 1,522,902 25,244,000,000 Saudi Arabia Middle East 1960 -- 32,275,687 2,149,690 10,460,710 266,578,000,000 United Arab Emirates Middle East 1967 -- 9,269,612 83,600 3,106,077 97,800,000,000 Venezuela South America 1960 -- 31,568,179 912,050 2,276,967 299,953,000,000 OPEC Total 478,498,000 12,150,695 35,221,740 1,209,103,000,000 World Total 7,618,511,000 510,072,000 80,622,287 1,650,585,000,000 OPEC Percent 6 % 2 % 44 % 73 %
  Fact 2.0: Algeria (North Africa): membership from 1969; population 40,606,052 (2016 est.); area 2,381,740 km²; oil production 1,348,361 bbl/day (2016); proven reserves 12,200,000,000 bbl (2016).
  Fact 2.1: Angola (Southern Africa): membership from 2007; population 28,813,463; area 1,246,700 km²; oil production 1,769,615 bbl/day; proven reserves 8,423,000,000 bbl.
  Fact 2.2: Ecuador (South America): membership 1973 to 1992 and from 2007; population 16,385,068; area 283,560 km²; oil production 548,421 bbl/day; proven reserves 8,273,000,000 bbl.
  Fact 2.3: Equatorial Guinea (Central Africa): membership from 2017; population 1,221,490; area 28,051 km²; oil production 227,000 bbl/day; proven reserves 1,100,000,000 bbl.
  Fact 2.4: Gabon (Central Africa): membership 1975 to 1995 and from 2016; population 1,979,786; area 267,667 km²; oil production 210,820 bbl/day; proven reserves 2,000,000,000 bbl.
  Fact 2.5: Iran (Middle East): membership from 1960; population 80,277,428; area 1,648,000 km²; oil production 3,990,956 bbl/day; proven reserves 157,530,000,000 bbl.
  Fact 2.6: Iraq (Middle East): membership from 1960; population 37,202,572; area 437,072 km²; oil production 4,451,516 bbl/day; proven reserves 143,069,000,000 bbl.
  Fact 2.7: Kuwait (Middle East): membership from 1960; population 4,052,584; area 17,820 km²; oil production 2,923,825 bbl/day; proven reserves 101,500,000,000 bbl.
  Fact 2.8: Libya (North Africa): membership from 1962; population 6,293,253; area 1,759,540 km²; oil production 384,686 bbl/day; proven reserves 48,363,000,000 bbl.
  Fact 2.9: Nigeria (West Africa): membership from 1971; population 185,989,640; area 923,768 km²; oil production 1,999,885 bbl/day; proven reserves 37,070,000,000 bbl.
  Fact 2.10: Qatar (Middle East): membership from 1961; population 2,569,804; area 11,437 km²; oil production 1,522,902 bbl/day; proven reserves 25,244,000,000 bbl.
  Fact 2.11: Saudi Arabia (Middle East): membership from 1960; population 32,275,687; area 2,149,690 km²; oil production 10,460,710 bbl/day; proven reserves 266,578,000,000 bbl.
  Fact 2.12: United Arab Emirates (Middle East): membership from 1967; population 9,269,612; area 83,600 km²; oil production 3,106,077 bbl/day; proven reserves 97,800,000,000 bbl.
  Fact 2.13: Venezuela (South America): membership from 1960; population 31,568,179; area 912,050 km²; oil production 2,276,967 bbl/day; proven reserves 299,953,000,000 bbl.
  Fact 2.14: OPEC total: population 478,498,000; area 12,150,695 km²; oil production 35,221,740 bbl/day; proven reserves 1,209,103,000,000 bbl.
  Fact 2.15: World total: population 7,618,511,000; area 510,072,000 km²; oil production 80,622,287 bbl/day; proven reserves 1,650,585,000,000 bbl.
  Fact 2.16: OPEC percent of the world: population 6%; area 2%; oil production 44%; proven reserves 73%.

Retrieved items:
<item 1>
As of May 2017, OPEC had 14 members across the Middle East, Africa, and South America; Indonesia was a former member, and Sudan had applied. In 2016, members
produced about 44% of global oil and held 73% of proven reserves. Two-thirds of OPEC’s production and reserves were concentrated in six Persian Gulf countries.
OPEC aims to coordinate members’ petroleum policies, stabilize markets, ensure reliable supply and producer income, and provide a fair return
</item 1>

<item 2>
Founded in Baghdad in 1960 by Iran, Iraq, Kuwait, Saudi Arabia, and Venezuela, OPEC coordinates oil policies to stabilize markets, supply, and producer
revenues. Its 14 members in 2018 held 73% of proven reserves and produced about 44% of global oil. Saudi Arabia is its de facto leader, but differing interests
and quota cheating limit cohesion. Oil shocks boosted OPEC’s influence; geopolitical crises and non-OPEC supply have challenged it. In 2014
</item 2>

<item 3>
OPEC
As of 2016 , the 14 countries accounted for an estimated 44 percent of global oil production and 73 percent of the world 's `` proven '' oil reserves , giving
OPEC a major influence on global oil prices that were previously determined by American - dominated multinational oil companies . OPEC 's stated mission is ``
to coordinate and unify the petroleum policies of its member countries and ensure the stabilization of oil markets , in order to secure an efficient , economic
and regular supply of petroleum to consumers , a steady income to producers , and a fair return on capital for those investing in the petroleum industry . ''
The organization is also a significant provider of information about the international oil market . As of May 2017 , OPEC 's members are Algeria , Angola ,
Ecuador , Equatorial Guinea , Gabon , Iran , Iraq , Kuwait , Libya , Nigeria , Qatar , Saudi Arabia ( the de facto leader ) , United Arab Emirates , and
Venezuela , while Indonesia is a former member . Two - thirds of OPEC 's oil production and reserves are in its six Middle Eastern countries that surround the
oil - rich Persian Gulf .
</item 3>

<item 4>
OPEC
The formation of OPEC marked a turning point toward national sovereignty over natural resources , and OPEC decisions have come to play a prominent role in the
global oil market and international relations . The effect can be particularly strong when wars or civil disorders lead to extended interruptions in supply . In
the 1970s , restrictions in oil production led to a dramatic rise in oil prices and OPEC 's revenue and wealth , with long - lasting and far - reaching
consequences for the global economy . In the 1980s , OPEC started setting production targets for its member nations ; and generally when the production targets
are reduced , oil prices increase , most recently from the organization 's 2008 and 2016 decisions to trim oversupply . Economists often cite OPEC as a textbook
example of a cartel that cooperates to reduce market competition , but whose consultations are protected by the doctrine of state immunity under international
law . In December 2014 , `` OPEC and the oil men '' ranked as # 3 on Lloyd 's list of `` the top 100 most influential people in the shipping industry '' .
</item 4>

<item 5>
OPEC’s influence on international trade is periodically challenged by expanding non-OPEC energy supplies and by member countries exceeding production limits or
pursuing conflicting interests. The text outlines its membership and governance, market research and oil benchmarks, and history from its founding and expansion
through major oil crises, supply disruptions, and periods of volatility.
</item 5>

<item 6>
OPEC
A statement released by OPEC on 10 September 2008 confirmed Indonesia 's withdrawal , noting that OPEC `` regretfully accepted the wish of Indonesia to suspend
its full membership in the organization , and recorded its hope that the country would be in a position to rejoin the organization in the not - too - distant
future . '' 2008 production dispute ( edit ) Countries by net oil exports ( 2008 ) The differing economic needs of OPEC member states often affect the internal
debates behind OPEC production quotas . Poorer members have pushed for production cuts from fellow members , to increase the price of oil and thus their own
revenues . These proposals conflict with Saudi Arabia 's stated long - term strategy of being a partner with the world 's economic powers to ensure a steady
flow of oil that would support economic expansion . Part of the basis for this policy is the Saudi concern that overly expensive oil or unreliable supply will
drive industrial nations to conserve energy and develop alternative fuels , curtailing the worldwide demand for oil and eventually leaving unneeded barrels in
the ground . To this point , Saudi Oil Minister Yamani famously remarked in 1973 : `` The Stone Age did n't end because we ran out of stones . ''
</item 6>

<item 7>
OPEC expanded from five founders to include Qatar, Indonesia, Libya, Abu Dhabi (later the UAE), Algeria, Nigeria, Ecuador and Gabon; by the early 1970s, members
produced over half the world’s oil. Angola joined in 2007 and Equatorial Guinea in 2017. Ecuador and Gabon left over fees and quota limits, then rejoined;
Indonesia, a net oil importer, left in 2008, rejoined in 2016, then temporarily suspended
</item 7>

<item 8>
OPEC
During 1961 -- 1975 , the five founding nations were joined by Qatar ( 1961 ) , Indonesia ( 1962 -- 2008 , rejoined 2014 - 2016 ) , Libya ( 1962 ) , United Arab
Emirates ( originally just the Emirate of Abu Dhabi , 1967 ) , Algeria ( 1969 ) , Nigeria ( 1971 ) , Ecuador ( 1973 -- 1992 , rejoined 2007 ) , and Gabon ( 1975
-- 1994 , rejoined 2016 ) . By the early 1970s , OPEC 's membership accounted for more than half of worldwide oil production . Indicating that OPEC is not
averse to further expansion , Mohammed Barkindo , OPEC 's Acting Secretary General in 2006 , urged his African neighbors Angola and Sudan to join , and Angola
did in 2007 , followed by Equatorial Guinea in 2017 . Since the 1980s , representatives from Egypt , Mexico , Norway , Oman , Russia , and other oil - exporting
nations have attended many OPEC meetings as observers , as an informal mechanism for coordinating policies .
</item 8>

<item 9>
OPEC (Organization of the Petroleum Exporting Countries) is an intergovernmental organization described as an international cartel. Founded in Baghdad in 1960
by Iran, Iraq, Kuwait, Saudi Arabia and Venezuela, it had 14 members as of February 2018: those five plus Algeria, Angola, Ecuador, Equatorial Guinea, Gabon,
Libya, Nigeria, Qatar and the United Arab Emirates. Its headquarters moved to Vienna in 1965, and English is its official language.
</item 9>

<item 10>
OPEC
However , their influence on international trade is periodically challenged by the expansion of non-OPEC energy sources , and by the recurring temptation for
individual OPEC countries to exceed production ceilings and pursue conflicting self - interests . Contents ( hide ) 1 Membership 1.1 Current member countries
1.2 Lapsed members 1.3 Observers 1.4 Leadership and decision - making 1.5 International cartel 1.6 Conflicts 2 Market information 2.1 Publications and research
2.2 Crude oil benchmarks 2.3 Spare capacity 3 History and impact 3.1 Post-WWII situation 3.2 1959 -- 1960 anger from exporting countries 3.3 1960 -- 1975
founding and expansion 3.4 1973 -- 1974 oil embargo 3.5 1975 -- 1980 Special Fund , now OFID 3.6 1975 hostage siege 3.7 1979 -- 1980 oil crisis and 1980s oil
glut 3.8 1990 -- 2003 ample supply and modest disruptions 3.9 2003 -- 2011 volatility 3.
</item 10>

<item 11>
OPEC strengthened national control over oil resources and became influential in global markets and international relations, especially during supply
disruptions. Production cuts drove sharp price and revenue increases in the 1970s; since the 1980s, member quotas have helped support prices, including cuts in
2008 and 2016. Often described as a cartel, OPEC presents itself as a stabilizing counterweight to the “Seven Sisters” oil companies. Members’ incentives to
exceed quotas limit collective influence. Its consultations
</item 11>

<item 12>
OPEC helps coordinate the oil industry, which requires long-term planning. In 2001 it partnered with five organizations to launch an oil-data initiative;
expanded as JODI in 2005, it now covers over 90% of global oil markets. GECF joined in 2014, extending coverage to nearly 90% of global natural-gas markets.
Since 2007, OPEC has published an annual World Oil Outlook with industry analysis and medium- and long-term supply-and
</item 12>

<item 13>
OPEC coordinates member policies through its Conference, the organization’s supreme authority, typically comprising oil ministers. Led administratively by the
Secretary General, it meets at least twice yearly in Vienna. Decisions generally follow unanimity and “one member, one vote,” with equal membership fees. Saudi
Arabia is OPEC’s de facto leader because of its export scale and ability to balance markets. Members have also faced claims of cartel-like coordination on
production and prices.
</item 13>

<item 14>
OPEC
In May 2008 , Indonesia announced that it would leave OPEC when its membership expired at the end of that year , having become a net importer of oil and being
unable to meet its production quota . It rejoined the organization in January 2016 , but announced another `` temporary suspension '' of its membership at year
- end when OPEC requested a 5 percent production cut . Some commentators consider that the United States was a de facto member of OPEC during its formal
occupation of Iraq , due to its leadership of the Coalition Provisional Authority in 2003 -- 2004 . But this is not borne out by the minutes of OPEC meetings ,
as no US representative attended in an official capacity . Observers ( edit ) Since the 1980s , representatives from Egypt , Mexico , Norway , Oman , Russia ,
and other oil - exporting nations have attended many OPEC meetings as observers . This arrangement serves as an informal mechanism for coordinating policies .
</item 14>

<item 15>
OPEC
OPEC - wikipedia OPEC Jump to : navigation , search Organization of the Petroleum Exporting Countries ( OPEC ) Flag Headquarters Vienna , Austria Official
language English Type International cartel Membership 14 states ( May 2017 ) ( show ) Algeria Angola Ecuador Equatorial Guinea Gabon Iran * Iraq * Kuwait *
Libya Nigeria Qatar Saudi Arabia * United Arab Emirates Venezuela * * founding member Leaders Secretary General Mohammed Barkindo Establishment Baghdad , Iraq
Statute September 1960 In effect January 1961 Currency Indexed as USD per barrel ( US $ / bbl ) Website OPEC.org Organization of the Petroleum Exporting
Countries ( OPEC , / ˈoʊpɛk / OH - pek , or OPEP in several other languages ) is an intergovernmental organization of 14 nations as of February 2018 , founded
in 1960 in Baghdad by the first five members ( Iran , Iraq , Kuwait , Saudi Arabia , and Venezuela ) , and headquartered since 1965 in Vienna , Austria .
</item 15>

<item 16>
The table lists 14 OPEC members across Africa, the Middle East and South America, with membership dates ranging from 1960 onward. In 2016, OPEC had about 478.5
million people and covered 12.15 million km². Its oil production was 35.2 million barrels per day and proven reserves totaled 1.209 trillion barrels—44% of
world production and 73% of reserves. Saudi Arabia had the highest listed production; Venezuela the largest reserves
</item 16>

<item 17>
OPEC
269,612 83,600 3,106,077 97,800,000,000 Venezuela South America 1960 -- 31,568,179 912,050 2,276,967 299,953,000,000 OPEC Total 478,498,000 12,150,695
35,221,740 1,209,103,000,000 World Total 7,618,511,000 510,072,000 80,622,287 1,650,585,000,000 OPEC Percent 6 % 2 % 44 % 73 % ^ Jump up to : One petroleum
barrel ( bbl ) is approximately 42 U.S. gallons , or 159 liters , or 0.159 m , varying slightly with temperature . To put the production numbers in context , a
supertanker typically holds 2,000,000 barrels ( 320,000 m ) , and the world 's current production rate would take approximately 56 years to exhaust the world 's
current proven reserves . ^ Jump up to : The five founding members attended the first OPEC conference in September 1960 .
</item 17>

<item 18>
OPEC
Jump up ^ The UAE was founded in December 1971 . Its OPEC membership originated with the Emirate of Abu Dhabi . Lapsed members ( edit ) Country Region
Membership Years Population ( 2016 est . ) Area ( km ) Oil Production ( bbl / day , 2016 ) Proven Reserves ( bbl , 2016 ) Indonesia Southeast Asia 1962 -- 2008
, Jan - Nov 2016 261,115,456 1,904,569 833,667 3,692,500,000 For countries that export petroleum at relatively low volume , their limited negotiating power as
OPEC members would not necessarily justify the burdens imposed by OPEC production quotas and membership costs . Ecuador withdrew from OPEC in December 1992 ,
because it was unwilling to pay the annual US $2 million membership fee and felt that it needed to produce more oil than it was allowed under its OPEC quota at
the time , although it rejoined in October 2007 . Similar concerns prompted Gabon to suspend membership in January 1995 ; it rejoined in July 2016 .
</item 18>

<item 19>
OPEC
Country Region Membership Years Population ( 2016 est . ) Area ( km ) Oil Production ( bbl / day , 2016 ) Proven Reserves ( bbl , 2016 ) Algeria North Africa
1969 -- 40,606,052 2,381,740 1,348,361 12,200,000,000 Angola Southern Africa 2007 -- 28,813,463 1,246,700 1,769,615 8,423,000,000 Ecuador South America 1973 --
1992 , 2007 -- 16,385,068 283,560 548,421 8,273,000,000 Equatorial Guinea Central Africa 2017 -- 1,221,490 28,051 227,000 1,100,000,000 Gabon Central Africa
1975 -- 1995 , 2016 -- 1,979,786 267,667 210,820 2,000,000,000 Iran Middle East 1960 -- 80,277,428 1,648,000 3,990,956 157,530,000,
</item 19>

<item 20>
OPEC
9 2003 -- 2011 volatility 3.10 2008 production dispute 3.11 2014 -- 2017 oil glut 3.12 2017 - 2018 Production cut 4 See also 5 References 6 External links
Membership ( edit ) Current member countries ( edit ) As of May 2017 , OPEC has 14 member countries : six in the Middle East ( Western Asia ) , six in Africa ,
and two in South America . According to the U.S. Energy Information Administration ( EIA ) , OPEC 's combined rate of oil production ( including gas condensate
) represented 44 percent of the world 's total in 2016 , and OPEC accounted for 73 percent of the world 's `` proven '' oil reserves , including 48 percent from
just the six Middle Eastern members : Approval of a new member country requires agreement by three - quarters of OPEC 's existing members , including all five
of the founders . In October 2015 , Sudan formally submitted an application to join , but it is not yet a member . Country Region Membership Years Population (
2016 est . )
</item 20>
=== END ITEM id=f77b8c1b24d0ab87 ===

=== ITEM id=758ad81b4440af3a ===
Gold sentences and facts:
Sentence 0:  He has acted in a few Off Broadway productions and has made appearances on American television shows such as "", "Person of Interest" and "" and video games such as "Grand Theft Auto V", "Red Dead Redemption", "" and "Red Dead Revolver".
  Fact 0.0: This person has acted in a few Off Broadway productions.
  Fact 0.1: This person has made appearances on American television shows such as Person of Interest.
  Fact 0.2: This person has made appearances on an American television show whose title is blank in the sentence.
  Fact 0.3: This person has made appearances in video games such as Grand Theft Auto V.
  Fact 0.4: This person has made appearances in video games such as Red Dead Redemption.
  Fact 0.5: This person has made appearances in video games such as Red Dead Revolver.
  Fact 0.6: This person has made appearances in a video game whose title is blank in the sentence.
Sentence 1: Red Dead Redemption is a Western action-adventure video game developed by Rockstar San Diego and published by Rockstar Games.
  Fact 1.0: Red Dead Redemption is a Western action-adventure video game.
  Fact 1.1: Red Dead Redemption was developed by Rockstar San Diego.
  Fact 1.2: Red Dead Redemption was published by Rockstar Games.

Retrieved items:
<item 1>
List of accolades received by Grand Theft Auto V
"Grand Theft Auto V" is an open world, action-adventure video game developed by Rockstar North and published by Rockstar Games.

 Players freely roam the fictional state of San Andreas (based on Southern California), composed of open countryside and the fictional city of Los Santos (based
on Los Angeles).

 The game was first announced on 25 October 2011, and was widely anticipated.

 At the 2012 Spike Video Game Awards (now the VGX), it was awarded Most Anticipated Game.

 It was released on 17 September 2013 for the PlayStation 3 and Xbox 360, on 18 November 2014 for the PlayStation 4 and Xbox One, and on 14 April 2015 for
Microsoft Windows.

 Review aggregator, Metacritic, assigned the game a normalised score of 97 out of 100, indicating "universal acclaim", based on 50 reviews for the PlayStation 3
version, 58 reviews for the Xbox 360 version, 66 reviews for the PlayStation 4 version and 14 reviews for the Xbox One version.
</item 1>

<item 2>
Tyler Bunch
Tyler T. Bunch (born February 10, 1970) is an American puppeteer, puppet designer, director, and actor.

 In addition to his work for the Jim Henson Company, Bunch has created and performed puppets for PBS, Nickelodeon and Disney's The Muppets Studio.

 He has acted in a few Off Broadway productions and has made appearances on American television shows such as "", "Person of Interest" and "" and video games
such as "Grand Theft Auto V", "Red Dead Redemption", "" and "Red Dead Revolver".

 Currently, he is directing the PBS children's television series "SeeMore's Playhouse".

 He is also currently scheduled to be one of the puppeteers for the musical stage adaptation of "Emmet Otter's Jug-Band Christmas".

 He resides in Stratford, Connecticut.
</item 2>

<item 3>
Red Dead
Red Dead is a series of western action-adventure video games developed by Rockstar San Diego and published by Rockstar Games.

 The first game, titled "Red Dead Revolver", was originally released for the PlayStation 2 and Xbox in May 2004.

 The second game, "Red Dead Redemption", was released for the PlayStation 3 and Xbox 360 in May 2010 to wide critical acclaim, and is considered one of the
greatest games of all time.

 The third entry in the series, "Red Dead Redemption II", is scheduled for release in Q2 2018 for PlayStation 4 and Xbox One.
</item 3>

<item 4>
Tom Clancy's Rainbow 6: Patriots
Tom Clancy's Rainbow 6: Patriots is a cancelled first-person shooter video game, part of the "Tom Clancy's Rainbow Six" series, announced on the cover of the
December 2011 issue of "Game Informer".

 It was to be published by Ubisoft, and was developed by the company's Montreal studio, with additional development by Ubisoft Toronto and Red Storm
Entertainment.

 Due to the death of Tom Clancy in October 2013, concern was raised that this game would become the last to bear his name.

 Ubisoft has since stated that they will continue putting Tom Clancy's name on future Tom Clancy titles out of respect for the late author.
</item 4>

<item 5>
3:10 to Yuma (2007 film)
3:10 to Yuma is a 2007 American Western film directed by James Mangold and produced by Cathy Konrad, and starring Russell Crowe and Christian Bale in the lead
roles, with supporting performances by Peter Fonda, Gretchen Mol, Ben Foster, Dallas Roberts, Alan Tudyk, Vinessa Shaw, and Logan Lerman.

 It is about a drought-impoverished rancher (Bale) who takes on the dangerous job of taking a notorious outlaw (Crowe) to justice.

 It is a remake of the , making it the second adaptation of Elmore Leonard's short story "Three-Ten to Yuma".

 Filming took place in various locations in New Mexico.

 "3:10 to Yuma" opened September 7, 2007, in the United States and received positive reviews from critics.
</item 5>

<item 6>
List of Grand Theft Auto V characters
Rockstar North's 2013 open world action-adventure video game "Grand Theft Auto V", published by Rockstar Games, deals with a trio of criminals and their efforts
to commit heists while under pressure from a corrupt government agency.

 The game's use of three lead protagonists is a break from series tradition.

 Three days after its release, "Grand Theft Auto V" had earned more than US $1 billion in sales, making it the fastest selling video game in history.

 Additionally, "Grand Theft Auto V" was voted Game of the Year from several gaming publications.

 The game's characters were created by writers Dan Houser and Rupert Humphries.

 The use of multiple lead protagonists, as well as the cast in general, has received generally positive reviews from gaming magazines and websites.
</item 6>

<item 7>
Robocalypse
Robocalypse is a real-time strategy video game developed and published by Vogster Entertainment for the Nintendo DS handheld video game console.

 It has only been released in North America.

 It was created by Jay Lender and Micah Wright, former writers for "The Angry Beavers", "SpongeBob SquarePants", and "Phineas and Ferb".
</item 7>

<item 8>
Red Dead Redemption
Red Dead Redemption is a Western action-adventure video game developed by Rockstar San Diego and published by Rockstar Games.

 It was released for PlayStation 3 and Xbox 360 consoles in May 2010.

 It is the second title in the "Red Dead" franchise, after 2004's "Red Dead Revolver".

 The game, set during the decline of the American Frontier in the year 1911, follows John Marston, a former outlaw whose wife and son are taken hostage by the
government in ransom for his services as a hired gun.

 Having no other choice, Marston sets out to bring the three members of his former gang to justice.
</item 8>

<item 9>
Tender Loving Care (video game)
Tender Loving Care is an interactive movie originally released in 1998 by Aftermath Media.

 It is a psychological thriller starring Michael Esposito, Beth Tegarden, and John Hurt as Dr. Turner.

 It was written and directed by David Wheeler and produced by Rob Landeros, who also designed the interactive features.

 The game was originally produced with the intention of releasing the game under the Trilobyte label, but Landeros was fired from the company before it was
released.

 "Tender Loving Care" was later released under Landeros's new company, Aftermath Media, on CD-ROM, with the option for users to watch the movie as a
feature-length film as opposed to interacting with the game.

 In October 2012 the game was re-released under the Trilobyte Games label on the Apple iOS platform.

 the game is based on the 1984 novel of the same name by Andrew Neiderman
</item 9>

<item 10>
Samurai Jack: The Shadow of Aku
Samurai Jack: The Shadow of Aku is an action-adventure video game released in 2004 by Adrenium Games and Published by Sega, in co-production with Warner Bros.

 Interactive Entertainment and Cartoon Network Interactive and based on the "Samurai Jack" animated television series on Cartoon Network.

 The series' original voice actors, including Phil LaMarr, Mako Iwamatsu, Jeff Bennett, John DiMaggio, and Jennifer Hale, reprised their respective roles for
the game.

 An Xbox version of the game was planned, but never released, even though it received "mixed" reviews according to the review aggregation website Metacritic.
</item 10>

<item 11>
Red Dead Revolver
Red Dead Revolver is a 2004 western action-adventure third-person shooter video game developed by Rockstar San Diego, published by Rockstar Games and
distributed by Take-Two Interactive for the PlayStation 2 and Xbox.

 It is the first game in the "Red Dead" series.
</item 11>

<item 12>
Take-Two Interactive
Take-Two Interactive Software, Inc. is an American multinational publisher and distributor of video games and video game peripherals. Take-Two wholly owns
publishers Rockstar Games and 2K Games.

 The company's headquarters are in New York City, with international headquarters in Windsor, United Kingdom.

 Development studio locations include San Diego, Vancouver, Toronto and Novato, California.

 Notable game series published by Take-Two include "Grand Theft Auto", "Civilization", "NBA 2K", "BioShock" and "Borderlands".

 As owner of 2K Games, Take-Two publishes its 2K Sports titles, and creates free-to-play mobile titles through Social Point.

 It also acted as the publisher of Bethesda Softworks's 2006 game, "".

 As of September 2017, it is the third largest publicly-traded game company (after Activision Blizzard and Electronic Arts) in the Americas and Europe.
</item 12>

<item 13>
SpongeBob SquarePants: Battle for Bikini Bottom
SpongeBob SquarePants: Battle for Bikini Bottom is a 2003 video game based on the animated series of the same name, developed by Heavy Iron Studios, AWE Games,
and Vicarious Visions, and published by THQ.

 The game was released for the PlayStation 2, Game Boy Advance (GBA), Xbox, and Nintendo GameCube consoles as well as a port for Microsoft Windows.

 The Microsoft Windows version of the game is a point-and-click adventure game, whereas the 6th generation platforms received a 3D platformer.

 The Game Boy Advance version received a 2D platformer.

 All versions of the game feature an original storyline, in which the player attempts to defend Bikini Bottom from an invasion of robots created by Plankton
with a machine called the Duplicatotron 3000, playing as SpongeBob in all versions, as well as Patrick and Sandy in the console versions.

 The game was released on October 31, 2003, in North America and in Europe on November 28, 2003.
</item 13>

<item 14>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 14>

<item 15>
List of accolades received by Grand Theft Auto V
Within twenty-four hours of its release, "Grand Theft Auto V" generated more than $815.7 million in worldwide revenue, equating to approximately 11.21 million
copies sold for Take Two.

 Three days after release, the game had surpassed one billion dollars in sales, making it the fastest selling entertainment product in history.
</item 15>

<item 16>
Controversies surrounding Grand Theft Auto V
Target's Australian division pulled the game from their 300 stores following a Change.org petition that claimed the game "encourages players to commit sexual
violence and kill women", despite the petition being criticised as misleading and portrayals of sexual violence in games already illegal in Australia.
</item 16>

<item 17>
Controversies surrounding Grand Theft Auto V
"Grand Theft Auto V" is an open world, action-adventure video game developed by Rockstar North and published by Rockstar Games.

 Upon its 17 September 2013 release on PlayStation 3 and Xbox 360, the game generated controversies related to its violence and depiction of women.

 A mission that requires players to use torture equipment in a hostage interrogation polarised reviewers, who noted its political commentary but felt that the
torture sequence was in poor taste.

 The mission also received criticism from politicians and anti-torture charity groups.

 The game became subject to widespread online debate over its portrayal of women, particularly in the wake of backlash against GameSpot journalist Carolyn Petit
after she claimed the game was misogynystic in her review.

 After Petit's review webpage received more than 20,000 largely negative comments, many journalists defended her right to an opinion and lamented the gaming
community's defensiveness towards criticism.

 Television personality Karen Gravano and actress Lindsay Lohan both filed lawsuits against Rockstar in allegation that characters in the game were based on
their likenesses.
</item 17>

<item 18>
Red Dead Redemption II
Red Dead Redemption II is an upcoming western action-adventure video game developed and published by Rockstar Games for release on PlayStation 4 and Xbox One in
Q2 2018.

 The game is a prequel to the 2010 title "Red Dead Redemption" and will be the third entry in the "Red Dead" series.

 It follows outlaw Arthur Morgan, a member of the Dutch van der Linde gang.
</item 18>

<item 19>
Grand Theft Auto: Vice City Stories
Grand Theft Auto: Vice City Stories is an open world action-adventure video game developed by Rockstar Leeds in conjunction with Rockstar North and published by
Rockstar Games.

 Released on 31 October 2006 for the PlayStation Portable and later for the PlayStation 2 on 5 March 2007.

 The game is the tenth instalment in the "Grand Theft Auto" series and the sixth and last game in the 3D universe.

 This was also the last game in the series to use well-known and Hollywood voice talent; "Grand Theft Auto IV" onward would instead use lesser-known and unknown
voice actors.

 It is a prequel to "" and successor to the previous PSP release, "".

 Vice City is a representation of Miami, Florida.
</item 19>

<item 20>
Development of Grand Theft Auto V
An approximately 1,000-person team developed "Grand Theft Auto V", an action-adventure video game, over several years.

 Rockstar Games released "Grand Theft Auto V" on 17 September 2013 for PlayStation 3 and Xbox 360, on 18 November 2014 for PlayStation 4 and Xbox One, and on 14
April 2015 for Microsoft Windows, as the fifteenth entry in the "Grand Theft Auto" series.

 Development began soon after "Grand Theft Auto IV"' s release and was led by Rockstar North's core 360-person team, who collaborated with several other
international Rockstar Games studios.

 The team considered the game a spiritual successor to many of their previous projects like "Red Dead Redemption" and "Max Payne 3".

 After its unexpected announcement in 2011, the game was fervently promoted with press showings, cinematic trailers, viral marketing strategies and special
editions. Its release date, though subject to several delays, was widely anticipated.
</item 20>
=== END ITEM id=758ad81b4440af3a ===

=== ITEM id=6cda4fd4d6340081 ===
Gold sentences and facts:
Sentence 0: In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 , the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into effect , that the two - day weekend was adopted nationwide .
  Fact 0.0: In 1908, the first five-day workweek in the United States was instituted by a New England cotton mill.
  Fact 0.1: The New England cotton mill instituted the five-day workweek so that Jewish workers would not have to work on the Sabbath from sundown Friday to sundown Saturday.
  Fact 0.2: In 1926, Henry Ford began shutting down his automotive factories for all of Saturday and Sunday.
  Fact 0.3: In 1929, the Amalgamated Clothing Workers of America Union was the first union to demand a five-day workweek.
  Fact 0.4: In 1929, the Amalgamated Clothing Workers of America Union received a five-day workweek.
  Fact 0.5: After that, the rest of the United States slowly followed.
  Fact 0.6: The two-day weekend was not adopted nationwide until 1940.
  Fact 0.7: The two-day weekend was adopted nationwide in 1940, when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40-hour workweek went into effect.

Retrieved items:
<item 1>
Workweek and weekend
Jump up ^ `` Maximum weekly working hours '' . HMG . June 27 , 2014 . Retrieved October 25 , 2014 . Jump up ^ `` Holiday entitlement '' . Jump up ^ `` UK bank
holidays '' . Jump up ^ Directgov : Working time limits ( the 48 - hour week ) , business trading hours law . Jump up ^ Dunung , Sanjyot P. ( 2015 - 01 - 15 ) .
bWise : Doing Business in India . Atma Global . ISBN 978 - 0 - 9905459 - 2 - 7 . Jump up ^ `` Algeria switches weekend , again '' . BBC News . August 14 , 2009
. ^ Jump up to : `` Country Information '' . Jump up ^ `` Jordan shifts weekend to Friday - Saturday '' . Associated Press International . December 25 , 2000 .
Jump up ^ `` Jordan Announces new Friday / Saturday Weekend '' . wfn.org . January 5 , 2000 . Retrieved August 23 , 2016 .
</item 1>

<item 2>
Workweek and weekend
In 2014 , the average workweek was 45.8 hours for men and 37.1 hours for women . Japan ( edit ) The standard business office working week in Japan begins on
Monday and ends on Friday , 40 hours per week . This system became common between 1980 and 2000 . Before then , most workers in Japan worked full - time from
Monday to Friday and a half day on Saturday , 45 -- 48 hours per week . Public schools and facilities ( excluding city offices ) are generally open on Saturdays
for half a day . Mexico ( edit ) Mexico has a 48 - hour work week ( 8 hours × 6 days ) , it is a custom in most industries and trades to work half day on
Saturday . Most public employees work Monday to Friday as well in some office companies . Shops and retailers open on Saturday and Sunday in most large cities .
Mongolia ( edit ) Mongolia has a Monday to Friday working week , with a normal maximum time of 40 hours . Most shops are also open on weekends , many large
retail chains having full opening hours even on Sunday .
</item 2>

<item 3>
Workweek and weekend
The Sydney Morning Herald . Retrieved 10 June 2017 . ^ Jump up to : Witold Rybczynski ( August 1991 ) . `` Waiting for the Weekend '' . The Atlantic . pp. 35 --
52 . Jump up ^ Sahadi , Jeanne ( 2007 - 06 - 07 ) . `` 22 % of workers work more than 48 hours a week , study finds -- Jun. 7 , 2007 '' . Money.cnn.com .
Retrieved 2016 - 09 - 10 . Jump up ^ Gapminder Foundation ( 2011 ) `` Gapminder World '' graph of working hours per week plotted against purchasing power - and
inflation - adjusted GDP per capita over time Archived November 27 , 2016 , at the Wayback Machine . gapminder.org ^ Jump up to : Hunnicutt , B.K. ( 1984 ) ``
The End of Shorter Hours '' Archived March 21 , 2015 , at the Wayback Machine . Labor History 25 : 373 -- 404 ^ Jump up to : Lombardo , C.N.
</item 3>

<item 4>
Workweek and weekend
1 Soviet Union 3.17 Singapore 3.18 South Africa 3.19 Thailand 3.20 United States 3.21 Vietnam 4 See also 5 References History ( edit ) Part of a series on
Organised labour Labour movement ( show ) Timeline New Unionism Proletariat Social Movement Unionism Socialism Syndicalism Anarcho - syndicalism Labour rights (
hide ) Child labour Eight - hour day Five - day work week Annual leave Collective bargaining Minimum wage Occupational safety and health Trade unions ( show )
Trade unions by country Trade union federations International comparisons ITUC IWA WFTU Strike action ( show ) Chronological list of strikes General strike
Secondary action Sitdown strike Work - to - rule Labour parties ( show ) Australian British Dutch Irish Israeli New Zealand Norwegian List of Labour parties
Academic disciplines ( show ) Industrial relations Labour economics Labour history Labour law This section needs expansion . You can help by adding to it . (
September 2013 ) A continuous seven - day cycle that runs throughout history paying no attention whatsoever to the phases of the moon , having a fixed day of
rest , was probably first practiced in Judaism , dated to the 6th century BC at the latest .
</item 4>

<item 5>
Graph query row:
entity: New England cotton mill
connections: [{'context': None, 'fact': None, 'relation': None, 'relationship': None, 'type': 'FROM_CHUNK'}, {'context': None, 'fact': None, 'relation': None,
'relationship': None, 'type': 'FROM_CHUNK'}, {'context': None, 'fact': None, 'relation': None, 'relationship': None, 'type': 'RELATED_TO'}, {'context': None,
'fact': None, 'relation': None, 'relationship': None, 'type': 'RELATED_TO'}]
dates: [{'date': '1908', 'name': 'Institution of the first five-day workweek in the United States'}]
</item 5>

<item 6>
Workweek and weekend
A number of provinces and municipalities across China , including Hebei , Jiangxi and Chongqing , have issued new policies , calling on companies to create 2.5
- day weekends . Under the plan , government institutions , state - owned companies , joint - ventures and privately held companies are to be given incentives
to allow their workers to take off at noon on Friday before coming back to the office on Monday . Hong Kong ( edit ) In Hong Kong , a typical working week for
local enterprises begins on Monday and ends at 1pm on Saturday , although most employees have alternate Saturdays off . After the introduction of the five - day
working week for the majority of government departments in 2006 , most multinational enterprises and large local companies followed suit , extended the working
day from 9am to 6pm so as to adopt a five - day work week . Despite the aforementioned official hours , many employees work overtime , and in the case of the
financial industry in particular , working 12 - hour days on a chronic basis is not uncommon . Most commercial establishments in the retail sector such as
restaurants , shops and cinemas , as well as public venues such as museums and libraries are open on Saturdays , Sundays and most public holidays .
</item 6>

<item 7>
Workweek and weekend
Retail businesses mostly operate Monday through Saturday , with larger establishments being open seven days a week . China ( edit ) In China , there is a five -
day Monday - Friday working week , prior to which work on Saturday was standard . China began the two - day Saturday -- Sunday weekend on May 1 , 1995 . Most
government employees work 5 days a week ( including officials and industrial management ) . Most manufacturing facilities operate on Saturdays as well . However
, most shops , museums , cinemas and commercial establishments open on Saturdays , Sundays and holidays . Banks are also open throughout the weekend and on most
public holidays . During the period of public holidays , swapped holidays are common between the actual holiday and weekend , so a three - day or seven - day
holiday periods are created . The nearby Saturday or Sunday may be changed to a normal working day . For example , on a three - day holiday period , if the
actual holiday falls on a Tuesday , Monday will be swapped as a holiday , and citizens are required to work on the previous Saturday .
</item 7>

<item 8>
Workweek and weekend
See One fixed day off and one flexible rest day policy . Tanzania 40 Monday -- Friday 9 Togo 40 Monday -- Friday 8 Thailand 40 Monday -- Friday 8 Trinidad and
Tobago 40 Monday -- Friday 8 Tunisia 40 Monday -- Friday 8 Turkey 45 Monday -- Friday 9 Ukraine 40 Monday -- Friday 8 United Arab Emirates 40 - 45 ( 30 during
Ramadan ) Sunday -- Thursday ( since September 2006 ) 8 to 9 ( regular hours minus 2 hours during Ramadan for all employees ) United Kingdom 40 Monday -- Friday
8 United States 40 Monday -- Friday 8 Uganda 48 Monday -- Saturday 8 Vietnam 40 Monday -- Friday 8 Yemen 40 Sunday -- Thursday 8 Congo , Democratic Republic of
40 Monday -- Friday 8 Zambia 40 Monday -- Friday 8 Zimbabwe 40 Monday -- Friday 8 ; Most people work half a day on Saturday Australia ( edit ) In Australia the
working week begins on Monday and terminates on Friday . An eight - hour working day is the norm .
</item 8>

<item 9>
Workweek and weekend
Most countries have adopted a two - day weekend , however , the days of the weekend differ according to religious tradition , i.e. either Thursday -- Friday ,
Friday -- Saturday , or Saturday -- Sunday , with the previous evening post-work often considered part of the weekend . Proposals have continued to be put
forward for further reductions in the number of days or hours worked per week , on the basis of predicted social and economic benefits . Contents ( hide ) 1
History 2 Length 3 Around the world 3.1 Australia 3.2 Brazil 3.3 Chile 3.4 China 3.4. 1 Hong Kong 3.5 Colombia 3.6 European Union members 3.6. 1 Austria 3.6. 2
Belgium 3.6. 3 Bulgaria 3.6. 4 Croatia 3.6. 5 Czech Republic 3.6. 6 Denmark 3.6. 7 Estonia 3.6. 8 Finland 3.6. 9 France 3.6. 10 Greece 3.6. 11 Hungary 3.6. 12
Ireland 3.6.
</item 9>

<item 10>
Workweek and weekend
Haaretz . Retrieved 2016 - 09 - 10 . Jump up ^ `` Jappleng University ( Days of the Week ) '' . Jump up ^ `` Ley federal del trabajo '' ( PDF ) . Archived from
the original ( PDF ) on June 4 , 2014 . Retrieved May 23 , 2014 . Jump up ^ Vedic Books , The Vedic Week . Jump up ^ `` MYREPUBLICA.com -- News in English from
Nepal : Fast , Full & Factual News '' . Jump up ^ `` Basic Guide to Working Hours -- Department of Labour '' . Labour.gov.za . Retrieved 2016 - 09 - 10 . Jump
up ^ `` Average full - time workweek is 47 hours , Gallup says '' . LA Times . 2014 - 08 - 29 . Retrieved 2016 - 09 - 10 . Jump up ^ `` Non-Traditional Work
Hours and Retention '' . tnsemployeeinsights.com . Jump up ^ Vietnam Labor Laws and Regulations Handbook : Strategic Information and Basic Laws Jump up ^
http://www.vietnamcheaptours.
</item 10>

<item 11>
Workweek and weekend
In some Christian traditions , Sunday is the `` day of rest and worship '' . Jewish Shabbat or Biblical Sabbath lasts from sunset on Friday to the fall of full
darkness on Saturday ; as a result , the weekend in Israel is observed on Friday -- Saturday . Some Muslim - majority countries historically had a Thursday --
Friday or Friday -- Saturday weekend ; however , recently many such countries have shifted from Thursday -- Friday to Friday -- Saturday , or to Saturday --
Sunday . The Christian Sabbath was just one day each week , but the preceding day ( the Jewish Sabbath ) came to be taken as a holiday as well in the twentieth
century . This shift has been accompanied by a reduction in the total number of hours worked per week , following changes in employer expectations . The present
- day concept of the ' week - end ' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary
arrangement between factory owners and workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed
on Monday morning . The Amalgamated Clothing Workers of America Union was the first to successfully demand a five - day work week in 1929 .
</item 11>

<item 12>
Workweek and weekend
Of the remaining 50 % , 23 % have taken steps to reform their 6 - day workweek through such measures as reducing the working week from 6 days to 5.5 days .
United states ( edit ) The standard working week in the United States begins on Monday and ends on Friday , 40 hours per week , with Saturday and Sunday being
weekend days . However , in practice , only 42 % of employees work 40 - hour weeks . The average workweek for full - time employees is 47 hours . Most stores
are open for business on Saturday and often on Sunday as well , except in a few places where prohibited by law ( see Blue law ) . Increasingly , employers are
offering compressed work schedules to employees . Some government and corporate employees now work a 9 / 80 work schedule ( 80 hours over 9 days during a two -
week period ) -- commonly 9 hour days Monday to Thursday , 8 hours on one Friday , and off the following Friday . Jobs in healthcare , law enforcement ,
transportation , retail , and other service positions commonly require employees to work on the weekend or to do shift work .
</item 12>

<item 13>
Workweek and weekend
Retrieved 18 October 2016 . Jump up ^ Stuart , H. ( January 7 , 2012 ) `` Cut the working week to a maximum of 20 hours , urge top economists '' Archived
November 20 , 2012 , at the Wayback Machine . The Guardian Jump up ^ Schachter , H. ( February 10 , 2012 ) `` Save the world with a 3 - day work week ''
Archived May 5 , 2016 , at the Wayback Machine . Globe and Mail Jump up ^ Baker , D. ( January 27 , 2009 ) `` Pass the stimulus -- then help shorten the work
week '' Archived March 4 , 2016 , at the Wayback Machine . New York Daily News Jump up ^ Abate , T. ( July 11 , 2010 ) `` Get to Work : Want more jobs ? Shorten
the workweek '' Archived July 12 , 2010 , at the Wayback Machine .
</item 13>

<item 14>
Workweek and weekend
A series of workweek reforms in the mid-to - late 2000s and early 2010s brought much of the Arab World in synchronization with the majority of countries around
the world , in terms of working hours , the length of the workweek , and the days of the weekend . The International Labour Organization ( ILO ) currently
defines a workweek exceeding 48 hours as excessive . A 2007 study by the ILO found that at least 614.2 million people around the world were working excessive
hours . Length ( edit ) This day planner chart ( which can be used for any months ) shows the workweek days as white boxes and the weekend days as light blue -
coloured boxes . Actual workweek lengths have been falling in the developed world . Every reduction of the length of the workweek has been accompanied by an
increase in real per - capita income . In the United States , the workweek length reduced slowly from before the Civil War to the turn of the 20th century . A
rapid reduction took place from 1900 to 1920 , especially between 1913 and 1919 , when weekly hours fell by about eight percent .
</item 14>

<item 15>
Workweek and weekend
In 1926 , Henry Ford standardized on a five - day workweek , instead of the prevalent six days , without reducing employees ' pay . Hours worked stabilized at
about 49 per week during the 1920s , and during the Great Depression fell below 40 . During the Depression , President Herbert Hoover called for a reduction in
work hours in lieu of layoffs . Later , President Franklin Roosevelt signed the Fair Labor Standards Act of 1938 , which established a five - day , 40 - hour
workweek for many workers . The proportion of people working very long weeks has since risen , and the full - time employment of women has increased
dramatically . The New Economics Foundation has recommended moving to a 21 - hour standard workweek to address problems with unemployment , high carbon
emissions , low well - being , entrenched inequalities , overworking , family care , and the general lack of free time . The Center for Economic and Policy
Research states that reducing the length of the work week would slow climate change and have other environmental benefits . Around the world ( edit ) (
Countries listed alphabetically . Some countries have Saturday a normal school day .
</item 15>

<item 16>
Workweek and weekend
( February 4 , 2010 ) `` Shorter Workweek in a Tough Economy '' Archived November 28 , 2016 , at the Wayback Machine . Wisconsin Employment Law Letter (
hrhero.com ) Jump up ^ Rones et al. ( 1997 ) `` Trends in Hours of Work since the Mid-1970s '' Archived June 24 , 2016 , at the Wayback Machine . Monthly Labor
Review 120 ( 3 ) : 3 -- 12 Jump up ^ Coote , Anna ; Franklin , Jane ; Simms , Andrew ( February 2010 ) . `` 21 hours : Why a shorter working week can help us
all to flourish in the 21st century '' ( PDF ) . London : New Economics Foundation . ISBN 978 - 1 - 904882 - 70 - 1 . Archived from the original ( PDF ) on 9
February 2016 . Retrieved 18 October 2016 . Jump up ^ Stuart , H.
</item 16>

<item 17>
Workweek and weekend
Vietnam ( edit ) Vietnam has a standard 48 - hour six - day workweek . Monday to Friday are full workdays and Saturday is a partial day . Work typically begins
at 8 : 00 AM and lasts until 5 : 00 PM from Monday to Friday and until 12 : 00 PM on Saturdays . This includes a one - hour lunch break . Government offices and
banks follow a five - day workweek from Monday to Friday ... See also ( edit ) Organized labour portal Feria Labour and employment law Long weekend Business day
Calendar day Days of the week Shopping hours Saint Monday ( precursor of modern weekend ) TGIF Waiting for the Weekend Working time -- how much time people
spend working in a day , week , or year Work -- life balance References ( edit ) ^ Jump up to : http://www.etymonline.com/index.php?term=weekend ^ Jump up to :
Waiting for the Weekend , Witold Rybzinski , 1991 Jump up ^ Eviatar Zerubavel ( 1989 - 03 - 15 ) . The Seven Day Circle : The History and Meaning of the Week .
University of Chicago Press .
</item 17>

<item 18>
Workweek and weekend
In 1908 , the first five - day workweek in the United States was instituted by a New England cotton mill so that Jewish workers would not have to work on the
Sabbath from sundown Friday to sundown Saturday . In 1926 , Henry Ford began shutting down his automotive factories for all of Saturday and Sunday . In 1929 ,
the Amalgamated Clothing Workers of America Union was the first union to demand a five - day workweek and receive it . After that , the rest of the United
States slowly followed , but it was not until 1940 , when a provision of the 1938 Fair Labor Standards Act mandating a maximum 40 - hour workweek went into
effect , that the two - day weekend was adopted nationwide . Over the succeeding decades , particularly in the 1940s , 1950s , and 1960s , an increasing number
of countries adopted either a Friday -- Saturday or Saturday -- Sunday weekend to harmonize with international markets .
</item 18>

<item 19>
Workweek and weekend
In Ancient Rome , every eight days there was a nundinae . It was a market day , during which children were exempted from school and plebs ceased from work in
the field and came to the city to sell the produce of their labor or practice religious rites. . The French Revolutionary Calendar had ten - day weeks ( called
décades ) and allowed décadi , one out of the ten days , as a leisure day . In cultures with a four - day week , the three Sabbaths derives from the culture 's
main religious tradition : Friday ( Muslim ) , Saturday ( Jewish ) , and Sunday ( Christian ) . The present - day concept of the relatively longer ' week - end
' first arose in the industrial north of Britain in the early part of nineteenth century and was originally a voluntary arrangement between factory owners and
workers allowing Saturday afternoon off from 2pm in agreement that staff would be available for work sober and refreshed on Monday morning . The Oxford English
Dictionary traces the first use of the term weekend to the British magazine Notes and Queries in 1879 .
</item 19>

<item 20>
Workweek and weekend
Singapore ( edit ) In Singapore the common working week is 5 - day work week , which runs from Monday to Friday beginning 8 : 30 a.m. and end at 5 p.m. -- 6
p.m. Some companies work a half day on Saturdays . Shops , supermarkets and malls are open seven days a week and on most public holidays . South Africa ( edit )
In South Africa the working week traditionally was Monday to Friday with a half - day on Saturday and Sunday a public holiday . However , since 2013 there have
been changes to the working week concept based on more than one variation . The week can be 5 days of work , or more . The maximum number of hours someone can
work in a week remains 45 . Thailand ( edit ) In Thailand the working week is Monday to Saturday for a maximum of 44 to 48 hours per week ( Saturday can be a
half or full day ) . However , government offices and some private companies have modernised through enacting the American and European standard of working
Monday through Friday . Currently , 50 % of the luxury beach resorts in Phuket have a five - day working week .
</item 20>
=== END ITEM id=6cda4fd4d6340081 ===
