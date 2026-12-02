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

=== ITEM id=23ea78d2694e067a ===
Gold sentences and facts:
Sentence 0: Because the states were preexisting political entities , the U.S. Constitution did not need to define or explain federalism in any one section but it often mentions the rights and responsibilities of state governments and state officials in relation to the federal government . The federal government has certain express powers ( also called enumerated powers ) which are powers spelled out in the Constitution , including the right to levy taxes , declare war , and regulate interstate and foreign commerce . In addition , the Necessary and Proper Clause gives the federal government the implied power to pass any law `` necessary and proper '' for the execution of its express powers . Other powers -- the reserved powers -- are reserved to the people or the states . The power delegated to the federal government was significantly expanded by the Supreme Court decision in McCulloch v. Maryland ( 1819 ) , amendments to the Constitution following the Civil War , and by some later amendments -- as well as the overall claim of the Civil War , that the states were legally subject to the final dictates of the federal government .
  Fact 0.0: The states were preexisting political entities.
  Fact 0.1: The U.S. Constitution did not need to define or explain federalism in any one section, because the states were preexisting political entities.
  Fact 0.2: The U.S. Constitution often mentions the rights and responsibilities of state governments and state officials in relation to the federal government.
  Fact 0.3: The federal government has certain express powers, also called enumerated powers.
  Fact 0.4: Express powers are powers spelled out in the Constitution.
  Fact 0.5: The federal government's express powers include the right to levy taxes.
  Fact 0.6: The federal government's express powers include the right to declare war.
  Fact 0.7: The federal government's express powers include the right to regulate interstate commerce.
  Fact 0.8: The federal government's express powers include the right to regulate foreign commerce.
  Fact 0.9: The Necessary and Proper Clause gives the federal government the implied power to pass any law 'necessary and proper' for the execution of its express powers.
  Fact 0.10: Other powers, the reserved powers, are reserved to the people or the states.
  Fact 0.11: The Supreme Court decision in McCulloch v. Maryland (1819) significantly expanded the power delegated to the federal government.
  Fact 0.12: Amendments to the Constitution following the Civil War significantly expanded the power delegated to the federal government.
  Fact 0.13: Some later amendments to the Constitution significantly expanded the power delegated to the federal government.
  Fact 0.14: The overall claim of the Civil War, that the states were legally subject to the final dictates of the federal government, significantly expanded the power delegated to the federal government.

Retrieved items:
<item 1>
Federalism
American government has evolved from a system of dual federalism to one of associative federalism . In `` Federalist No. 46 , '' James Madison asserted that the
states and national government `` are in fact but different agents and trustees of the people , constituted with different powers . '' Alexander Hamilton ,
writing in `` Federalist No. 28 , '' suggested that both levels of government would exercise authority to the citizens ' benefit : `` If their ( the peoples ' )
rights are invaded by either , they can make use of the other as the instrument of redress . '' ( 1 ) The United States is composed of fifty self - governing
states and several territories . Because the states were preexisting political entities , the U.S. Constitution did not need to define or explain federalism in
any one section but it often mentions the rights and responsibilities of state governments and state officials in relation to the federal government . The
federal government has certain express powers ( also called enumerated powers ) which are powers spelled out in the Constitution , including the right to levy
taxes , declare war , and regulate interstate and foreign commerce .
</item 1>

<item 2>
Federalism
Under the Constitution Act ( previously known as the British North America Act ) of 1867 , specific powers of legislation are allotted . Section 91 of the
constitution gives rise to federal authority for legislation , whereas section 92 gives rise to provincial powers . For matters not directly dealt with in the
constitution , the federal government retains residual powers ; however , conflict between the two levels of government , relating to which level has
legislative jurisdiction over various matters , has been a longstanding and evolving issue . Areas of contest include legislation with respect to regulation of
the economy , taxation , and natural resources . India ( edit ) Main article : Federalism in India Indian state governments led by various political parties The
Government of India ( referred to as the Union Government ) was established by the Constitution of India , and is the governing authority of a federal union of
29 states and 7 union territories . The government of India is based on a 3 tiered system , in which the Constitution of India delineates the subjects on which
each tier of government has executive powers . The Constitution originally provided for a two - tier system of government , the Union Government ( also known as
the Central Government ) , representing the Union of India , and the State governments .
</item 2>

<item 3>
Federalism
An amendment to the constitution of the United States must be ratified by three - quarters of either the state legislatures , or of constitutional conventions
specially elected in each of the states , before it can come into effect . In referendums to amend the constitutions of Australia and Switzerland it is required
that a proposal be endorsed not just by an overall majority of the electorate in the nation as a whole , but also by separate majorities in each of a majority
of the states or cantons . In Australia , this latter requirement is known as a double majority . Some federal constitutions also provide that certain
constitutional amendments can not occur without the unanimous consent of all states or of a particular state . The US constitution provides that no state may be
deprived of equal representation in the senate without its consent . In Australia , if a proposed amendment will specifically impact one or more states , then
it must be endorsed in the referendum held in each of those states . Any amendment to the Canadian constitution that would modify the role of the monarchy would
require unanimous consent of the provinces . The German Basic Law provides that no amendment is admissible at all that would abolish the federal system .
</item 3>

<item 4>
Federalism
In general , two extremes of federalism can be distinguished : at one extreme , the strong federal state is almost completely unitary , with few powers reserved
for local governments ; while at the other extreme , the national government may be a federal state in name only , being a confederation in actuality . In 1999
, the Government of Canada established the Forum of Federations as an international network for exchange of best practices among federal and federalizing
countries . Headquartered in Ottawa , the Forum of Federations partner governments include Australia , Brazil , Canada , Ethiopia , Germany , India , Mexico ,
Nigeria , and Switzerland . Examples of federalism ( edit ) Australia ( edit ) Main articles : Federalism in Australia and Federation of Australia Commonwealth
of Australia , consisting of its federal district , Australian Capital Territory ( red ) , the states of New South Wales ( pink ) , Queensland ( blue ) , South
Australia ( purple ) , Tasmania ( yellow , bottom ) , Victoria ( green ) , Western Australia ( orange ) and the territories of Northern Territory ( yellow , top
) and Jervis Bay Territory ( not shown ) . On the 1st of January 1901 the nation - state of Australia officially came into existence as a federation .
</item 4>

<item 5>
Federalism
neither a single large unitary state nor a league / confederation among several small states , but a hybrid of the two ) . In the course of the nineteenth
century the meaning of federalism would come to shift , strengthening to refer uniquely to the novel compound political form , while the meaning of
confederalism would remain at a league of states . Thus , this article relates to the modern usage of the word ' federalism ' . Modern federalism is a system
based upon democratic rules and institutions in which the power to govern is shared between national and provincial / state governments . The term federalist
describes several political beliefs around the world depending on context . Federalism is sometimes viewed as in the context of international negotiation as ``
the best system for integrating diverse nations , ethnic groups , or combatant parties , all of whom may have cause to fear control by an overly powerful center
. '' However , in some countries , those skeptical of federal prescriptions believe that increased regional autonomy is likely to lead to secession or
dissolution of the nation . In Syria , federalization proposals have failed in part because `` Syrians fear that these borders could turn out to be the same as
the ones that the fighting parties have currently carved out . ''
</item 5>

<item 6>
Federalism
- J. Proudhon , The Principle of Federation , 1863 . A Comparative Bibliography : Regulatory Competition on Corporate Law A Rhetoric for Ratification : The
Argument of the Federalist and its Impact on Constitutional Interpretation Brainstorming National ( in French ) Teaching about Federalism in the United States -
From the Education Resources Information Center Clearinghouse for Social Studies / Social Science Education Bloomington , Indiana . An Ottawa , Ontario , Canada
- based international organization for federal countries that share best practices among countries with that system of government Tenth Amendment Center
Federalism and States Rights in the U.S. BackStory Radio episode on the origins and current status of Federalism Constitutional law scholar Hester Lessard
discusses Vancouver 's Downtown Eastside and jurisdictional justice McGill University ,
</item 6>

<item 7>
Federalism
( November 2016 ) Malaysia ( edit ) Malaysia is a federal constitutional monarchy . South Africa ( edit ) Main article : Federalism in South Africa Although
South Africa bears some elements of a federal system , such as the allocation of certain powers to provinces , it is nevertheless constitutionally and
functionally a unitary state . Federalism in Europe ( edit ) Several federal systems exist in Europe , such as in Switzerland , Austria , Germany , Belgium ,
Bosnia and Herzegovina and the European Union . In Britain , an Imperial Federation was once seen as ( inter alia ) a method of solving the Home Rule problem in
Ireland ; federalism has long been proposed as a solution to the `` Irish Problem '' , and more lately , to the `` West Lothian question '' . French Revolution
( edit ) During the French Revolution , especially in 1793 , `` federalism '' had an entirely different meaning . It was a political movement to weaken the
central government in Paris by devolving power to the provinces . European Union ( edit ) Following the end of World War II , several movements began advocating
a European federation , such as the Union of European Federalists and the European Movement , founded in 1948 .
</item 7>

<item 8>
Federalism
This was reaffirmed by the Tenth Amendment to the United States Constitution , which reserves all powers and rights that are not delegated to the Federal
Government as left to the States and to the people . Bicameralism ( edit ) The structures of most federal governments incorporate mechanisms to protect the
rights of component states . One method , known as ' intrastate federalism ' , is to directly represent the governments of component states in federal political
institutions . Where a federation has a bicameral legislature the upper house is often used to represent the component states while the lower house represents
the people of the nation as a whole . A federal upper house may be based on a special scheme of apportionment , as is the case in the senates of the United
States and Australia , where each state is represented by an equal number of senators irrespective of the size of its population .
</item 8>

<item 9>
Federalism
Its distinctive feature , exemplified in the founding example of modern federalism by the United States of America under the Constitution of 1787 , is a
relationship of parity between the two levels of government established . It can thus be defined as a form of government in which there is a division of powers
between two levels of government of equal status . Federalism differs from confederalism , in which the general level of government is subordinate to the
regional level , and from devolution within a unitary state , in which the regional level of government is subordinate to the general level . It represents the
central form in the pathway of regional integration or separation , bounded on the less integrated side by confederalism and on the more integrated side by
devolution within a unitary state . Leading examples of the federation or federal state include the United States , Canada , Brazil , Germany , Switzerland ,
Argentina , Australia and India . Some also today characterize the European Union as the pioneering example of federalism in a multi-state setting , in a
concept termed the federal union of states . Contents ( hide ) 1 Overview 1.1 Explanations for adoption of federalist systems 2 European vs.
</item 9>

<item 10>
Federalism
5 , No. 3 , pp. E105 - 6 . http://www.on-federalism.eu/attachments/169_download.pdf Jump up ^ Wheare , Kenneth ( 1946 ) , pp. 31 - 2 . Jump up ^ See diagram
below . Jump up ^ Diamond , Martin ( 1961 ) `` The Federalist 's View of Federalism '' , in Benson , George ( ed . ) Essays in Federalism , Institute for
Studies in Federalism , Claremont , p. 22 . Downs , William ( 2011 ) ' Comparative Federalism , Confederalism , Unitary Systems ' , in Ishiyama , John and
Breuning , Marijke ( eds ) Twenty - first Century Political Science : A Reference Handbook , Sage , Los Angeles , Vol . I , pp. 168 - 9 . Hueglin , Thomas and
Fenna , Alan ( 2006 ) Comparative Federalism : A Systematic Inquiry , Broadview , Peterborough , p. 31 . Jump up ^ See Law , John ( 2013 ) , p. 104 .
</item 10>

<item 11>
Federalism
Jump up ^ See Law , John ( 2013 ) , p. 104 . http://www.on-federalism.eu/attachments/169_download.pdf This author identifies two distinct federal forms , where
before only one was known , based upon whether sovereignty ( conceived in its core meaning of ultimate authority ) resides in the whole ( in one people ) or in
the parts ( in many peoples ) . This is determined by the absence or presence of a right of secession for the parts . The structures are termed , respectively ,
the federal state ( or federation ) and the federal union of states ( or federal union ) . Jump up ^ Madison , James , Hamilton , Alexander and Jay , John (
1987 ) The Federalist Papers , Penguin , Harmondsworth , p. 259 . Jump up ^ Law , John ( 2012 ) ' Sense on Federalism ' , in Political Quarterly , Vol. 83 , No.
3 , p. 544 .
</item 11>

<item 12>
Federalism
they are already constitutional , parliamentary , and administratively modernized states ) . European vs. American federalism ( edit ) Main articles : Federal
Europe and Federalism in the United States In Europe , `` Federalist '' is sometimes used to describe those who favor a common federal government , with
distributed power at regional , national and supranational levels . Most European federalists want this development to continue within the European Union .
European federalism originated in post-war Europe ; one of the more important initiatives was Winston Churchill 's speech in Zürich in 1946 . In the United
States , federalism originally referred to belief in a stronger central government . When the U.S. Constitution was being drafted , the Federalist Party
supported a stronger central government , while `` Anti-Federalists '' wanted a weaker central government . This is very different from the modern usage of ``
federalism '' in Europe and the United States . The distinction stems from the fact that `` federalism '' is situated in the middle of the political spectrum
between a confederacy and a unitary state . The U.S.
</item 12>

<item 13>
Federalism
The U.S. Constitution was written as a reaction to the Articles of Confederation , under which the United States was a loose confederation with a weak central
government . In contrast , Europe has a greater history of unitary states than North America , thus European `` federalism '' argues for a weaker central
government , relative to a unitary state . The modern American usage of the word is much closer to the European sense . As the power of the Federal government
has increased , some people have perceived a much more unitary state than they believe the Founding Fathers intended . Most people politically advocating ``
federalism '' in the United States argue in favor of limiting the powers of the federal government , especially the judiciary ( see Federalist Society , New
Federalism ) . In Canada , federalism typically implies opposition to sovereigntist movements ( most commonly Quebec separatism ) . The governments of Argentina
, Australia , Brazil , India , and Mexico , among others , are also organized along federalist principles . Federalism may encompass as few as two or three
internal divisions , as is the case in Belgium or Bosnia and Herzegovina .
</item 13>

<item 14>
Federalism
See also ( edit ) Consociationalism Cooperative federalism Democratic World Federalists Federal Union Layer cake federalism Pillarisation States ' rights Union
of Utrecht World Federalist Movement Notes and references ( edit ) Jump up ^ In 1946 , scholar Kenneth Wheare observed that the two levels of government in the
US were ' co-equally supreme ' . In this he echoed the perspective of the founding fathers , James Madison in Federalist 39 having seen the several states as
forming ' distinct and independent portions of the supremacy ' in relation to the general government . Wheare , Kenneth ( 1946 ) Federal Government , Oxford
University Press , London , pp. 10 - 15 . Madison , James , Hamilton , Alexander and Jay , John ( 1987 ) The Federalist Papers , Penguin , Harmondsworth , p.
258 . Jump up ^ Law , John ( 2013 ) ' How Can We Define Federalism ? ' , in Perspectives on Federalism , Vol. 5 , No. 3 , pp. E105 - 6 .
</item 14>

<item 15>
Federalism
Other technical terms ( edit ) Fiscal federalism -- the relative financial positions and the financial relations between the levels of government in a federal
system . Formal federalism ( or ' constitutional federalism ' ) -- the delineation of powers is specified in a written constitution , which may or may not
correspond to the actual operation of the system in practice . Executive federalism refers in the English - speaking tradition to the intergovernmental
relationships between the executive branches of the levels of government in a federal system and in the continental European tradition to the way constituent
units ' execute ' or administer laws made centrally . Federalism as a political philosophy ( edit ) Main article : Federalist The meaning of federalism , as a
political movement , and of what constitutes a ' federalist ' , varies with country and historical context . Movements associated with the establishment or
development of federations can exhibit either centralising or decentralising trends . For example , at the time those nations were being established , factions
known as `` federalists '' in the United States and Australia advocated the formation of strong central government . Similarly , in European Union politics ,
federalists mostly seek greater EU integration .
</item 15>

<item 16>
Federalism
It is common that during the historical evolution of a federation there is a gradual movement of power from the component states to the centre , as the federal
government acquires additional powers , sometimes to deal with unforeseen circumstances . The acquisition of new powers by a federal government may occur
through formal constitutional amendment or simply through a broadening of the interpretation of a government 's existing constitutional powers given by the
courts . Usually , a federation is formed at two levels : the central government and the regions ( states , provinces , territories ) , and little to nothing is
said about second or third level administrative political entities . Brazil is an exception , because the 1988 Constitution included the municipalities as
autonomous political entities making the federation tripartite , encompassing the Union , the States , and the municipalities . Each state is divided into
municipalities ( municípios ) with their own legislative council ( câmara de vereadores ) and a mayor ( prefeito ) , which are partly autonomous from both
Federal and State Government . Each municipality has a `` little constitution '' , called `` organic law '' ( lei orgânica ) .
</item 16>

<item 17>
Federalism
In 1995 the Supreme Court rejected the Gun - Free School Zones Act in the Lopez decision , and also rejected the civil remedy portion of the Violence Against
Women Act of 1994 in the United States v. Morrison decision . Recently , the Commerce Clause was interpreted to include marijuana laws in the Gonzales v. Raich
decision . Dual federalism holds that the federal government and the state governments are co-equals , each sovereign . However , since the Civil War Era , the
national courts often interpret the federal government as the final judge of its own powers under dual federalism . The establishment of Native American
governments ( which are separate and distinct from state and federal government ) exercising limited powers of sovereignty , has given rise to the concept of ``
bi-federalism . '' Venezuela ( edit ) The Federal War ended in 1863 with the signing of the Treaty of Coche by both the centralist government of the time and
the Federal Forces . The United States of Venezuela were subsequently incorporated under a `` Federation of Sovereign States '' upon principles borrowed from
the Articles of Confederation of the United States of America .
</item 17>

<item 18>
Federalism
For other uses , see Federalism ( disambiguation ) . Federations Unitary states Part of a series on Politics Primary topics ( show ) Index of politics articles
Politics by country Politics by subdivision Political economy Political history Political history of the world Political philosophy Political systems ( show )
Anarchy City - state Democracy Federacy Feudalism Dictatorship Directory Meritocracy Monarchy Parliamentary Presidential Republic Semi-parliamentary
Semi-presidential Theocracy Academic disciplines ( show ) Political science ( political scientists ) International relations ( theory ) Comparative politics
Public administration ( show ) Bureaucracy ( street - level ) Adhocracy Policy ( show ) Public policy ( doctrine ) Domestic and foreign policy Civil society
Public interest Organs of government ( show ) Separation of powers Legislature Executive Judiciary Election commission Related topics ( show ) Sovereignty
Theories of political behavior Political psychology Biology and political orientation Political organisations Foreign electoral intervention Subseries ( hide )
Electoral systems Elections ( voting ) Federalism Form of government Ideology Political campaigning Political parties Federalism is the mixed or compound mode
of government , combining a general government ( the central or ' federal ' government ) with regional governments ( provincial , state , cantonal , territorial
or other sub-unit governments ) in a single political system .
</item 18>

<item 19>
Federalism
5 Sri Lanka 3.14. 6 Syria 3.14. 7 United Kingdom 4 Federalism as the anarchist and libertarian socialist mode of political organization 5 Christian Church 6
Constitutional structure 6.1 Division of powers 6.2 Bicameralism 6.3 Intergovernmental relations 6.4 Constitutional change 6.5 Other technical terms 7
Federalism as a political philosophy 8 Federalism as a conflict reducing device 9 See also 10 Notes and references 11 External links Overview ( edit ) The
pathway of regional integration or separation The terms ' federalism ' and ' confederalism ' both have a root in the Latin word foedus , meaning `` treaty ,
pact or covenant . '' Their common meaning until the late eighteenth century was a simple league or inter-governmental relationship among sovereign states based
upon a treaty . They were therefore initially synonyms . It was in this sense that James Madison in Federalist 39 had referred to the new United States as '
neither a national nor a federal Constitution , but a composition of both ' ( i.e.
</item 19>

<item 20>
Federalism
Retrieved 20 September 2014 . Jump up ^ Anarchist Writers . `` I. 5 What could the social structure of anarchy look like ? '' An Anarchist FAQ .
http://www.infoshop.org/page/AnarchistFAQSectionI5 Jump up ^ Arend Lijphart. 1977 . Democracy in Plural Societies : A Comparative Exploration . New Haven CT :
Yale University Press . Jump up ^ Henry E. Hale . Divided We Stand : Institutional Sources of Ethnofederal State Survival and Collapse . World Politics 56 ( 2 )
: 165 - 193 . Jump up ^ Dawn Brancati. 2009 . Peace by Design : Managing Intrastate Conflict through Decentralization . Oxford : Oxford UP . External links (
edit ) Look up federalism in Wiktionary , the free dictionary . Wikimedia Commons has media related to Federalism . P. - J. Proudhon , The Principle of
Federation , 1863 .
</item 20>
=== END ITEM id=23ea78d2694e067a ===

=== ITEM id=659c5607d04d9678 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 70 `` The Flash Reborn '' Glen Winter Story by : Andrew Kreisberg Teleplay by : Todd Helbing & Eric Wallace October 10 , 2017 ( 2017 - 10 - 10 ) T27. 13401 2.84 71 `` Mixed Signals '' Alexandra La Roche Jonathan Butler & Gabriel Garza October 17 , 2017 ( 2017 - 10 - 17 ) T27. 13402 2.54 72 `` Luck Be a Lady '' Armen V. Kevorkian Sam Chalsen & Judalina Neira October 24 , 2017 ( 2017 - 10 - 24 ) T27. 13403 2.62 73 `` Elongated Journey Into Night '' Tom Cavanagh Sterling Gates & Thomas Pound October 31 , 2017 ( 2017 - 10 - 31 ) T27. 13404 1.99 74 5 `` Girls Night Out '' Laura Belsey Lauren Certo & Kristen Kim November 7 , 2017 ( 2017 - 11 - 07 ) T27. 13405 2.38 75 6 `` When Harry Met Harry ... '' Brent Crowell Jonathan Butler & Gabriel Garza November 14 , 2017 ( 2017 - 11 - 14 ) T27. 13406 2.46 76 7 `` Therefore I Am '' David McWhirter Eric Wallace & Thomas Pound November 21 , 2017 ( 2017 - 11 - 21 ) T27. 13407 2.20 77 8 `` Crisis on Earth - X , Part 3 '' Dermott Downs Story by : Andrew Kreisberg & Marc Guggenheim Teleplay by : Todd Helbing November 28 , 2017 ( 2017 - 11 - 28 ) T27. 13408 2.82 78 9 `` Do n't Run '' Stefan Pleszczynski Sam Chalsen & Judalina Neira December 5 , 2017 ( 2017 - 12 - 05 ) T27. 13409 2.22 79 10 `` The Trial of The Flash '' Philip Chipera Lauren Certo & Kristen Kim January 16 , 2018 ( 2018 - 01 - 16 ) T27. 13410 2.51 80 11 `` The Elongated Knight Rises '' Alexandra La Roche Sterling Gates & Thomas Pound January 23 , 2018 ( 2018 - 01 - 23 ) T27. 13411 2.12 81 12 `` Honey , I Shrunk Team Flash '' Chris Peppe Sam Chalsen & Judalina Neira January 30 , 2018 ( 2018 - 01 - 30 ) T27. 13412 2.60 82 13 `` True Colors '' Tara Nicole Weyr Jonathan Butler & Gabriel Garza February 6 , 2018 ( 2018 - 02 - 06 ) T27. 13413 2.28 83 14 `` Subject 9 '' Ralph Hemecker Mike Alber & Gabe Snyder February 27 , 2018 ( 2018 - 02 - 27 ) T27. 13414 2.12 84 15 `` Enter Flashtime '' Gregory Smith Todd Helbing & Sterling Gates March 6 , 2018 ( 2018 - 03 - 06 ) T27. 13415 2.04 85 16 `` Run , Iris , Run '' Harry Jierjian Eric Wallace March 13 , 2018 ( 2018 - 03 - 13 ) T27. 13416 2.09 86 17 `` Null and Annoyed '' Kevin Smith Lauren Certo & Kristen Kim April 10 , 2018 ( 2018 - 04 - 10 ) T27. 13417 1.82 87 18 `` Lose Yourself '' Hanelle Culpepper Jonathan Butler & Gabriel Garza April 17 , 2018 ( 2018 - 04 - 17 ) T27. 13418 1.88 88 19 `` Fury Rogue '' Rachel Talalay Joshua V. Gilbert & Jeff Hersh April 24 , 2018 ( 2018 - 04 - 24 ) TBA 1.90 89 20 `` Therefore She Is '' Rob J. Greenlea Sterling Gates & Thomas Pound May 1 , 2018 ( 2018 - 05 - 01 ) TBA TBD 90 21 `` Harry and the Harrisons '' Kevin Mock Judalina Neira & Lauren Certo May 8 , 2018 ( 2018 - 05 - 08 ) TBA TBD 91 22 `` Think Fast '' Viet Nguyen Sam Chalsen & Kristen Kim May 15 , 2018 ( 2018 - 05 - 15 ) TBA TBD 92 23 `` We Are the Flash '' TBA TBA May 22 , 2018 ( 2018 - 05 - 22 ) TBA TBD
  Fact 0.0: Episode 70 overall is titled The Flash Reborn.
  Fact 0.1: The Flash Reborn was directed by Glen Winter.
  Fact 0.2: The Flash Reborn had story by Andrew Kreisberg and teleplay by Todd Helbing and Eric Wallace.
  Fact 0.3: The Flash Reborn aired October 10, 2017, with production code T27.13401 and 2.84 million U.S. viewers.
  Fact 0.4: Episode 71 overall is titled Mixed Signals.
  Fact 0.5: Mixed Signals was directed by Alexandra La Roche.
  Fact 0.6: Mixed Signals was written by Jonathan Butler and Gabriel Garza.
  Fact 0.7: Mixed Signals aired October 17, 2017, with production code T27.13402 and 2.54 million U.S. viewers.
  Fact 0.8: Episode 72 overall is titled Luck Be a Lady.
  Fact 0.9: Luck Be a Lady was directed by Armen V. Kevorkian.
  Fact 0.10: Luck Be a Lady was written by Sam Chalsen and Judalina Neira.
  Fact 0.11: Luck Be a Lady aired October 24, 2017, with production code T27.13403 and 2.62 million U.S. viewers.
  Fact 0.12: Episode 73 overall is titled Elongated Journey Into Night.
  Fact 0.13: Elongated Journey Into Night was directed by Tom Cavanagh.
  Fact 0.14: Elongated Journey Into Night was written by Sterling Gates and Thomas Pound.
  Fact 0.15: Elongated Journey Into Night aired October 31, 2017, with production code T27.13404 and 1.99 million U.S. viewers.
  Fact 0.16: Episode 74 overall is episode 5 of its season and is titled Girls Night Out.
  Fact 0.17: Girls Night Out was directed by Laura Belsey.
  Fact 0.18: Girls Night Out was written by Lauren Certo and Kristen Kim.
  Fact 0.19: Girls Night Out aired November 7, 2017, with production code T27.13405 and 2.38 million U.S. viewers.
  Fact 0.20: Episode 75 overall is episode 6 of its season and is titled When Harry Met Harry ...
  Fact 0.21: When Harry Met Harry ... was directed by Brent Crowell.
  Fact 0.22: When Harry Met Harry ... was written by Jonathan Butler and Gabriel Garza.
  Fact 0.23: When Harry Met Harry ... aired November 14, 2017, with production code T27.13406 and 2.46 million U.S. viewers.
  Fact 0.24: Episode 76 overall is episode 7 of its season and is titled Therefore I Am.
  Fact 0.25: Therefore I Am was directed by David McWhirter.
  Fact 0.26: Therefore I Am was written by Eric Wallace and Thomas Pound.
  Fact 0.27: Therefore I Am aired November 21, 2017, with production code T27.13407 and 2.20 million U.S. viewers.
  Fact 0.28: Episode 77 overall is episode 8 of its season and is titled Crisis on Earth - X, Part 3.
  Fact 0.29: Crisis on Earth - X, Part 3 was directed by Dermott Downs.
  Fact 0.30: Crisis on Earth - X, Part 3 had story by Andrew Kreisberg and Marc Guggenheim and teleplay by Todd Helbing.
  Fact 0.31: Crisis on Earth - X, Part 3 aired November 28, 2017, with production code T27.13408 and 2.82 million U.S. viewers.
  Fact 0.32: Episode 78 overall is episode 9 of its season and is titled Don't Run.
  Fact 0.33: Don't Run was directed by Stefan Pleszczynski.
  Fact 0.34: Don't Run was written by Sam Chalsen and Judalina Neira.
  Fact 0.35: Don't Run aired December 5, 2017, with production code T27.13409 and 2.22 million U.S. viewers.
  Fact 0.36: Episode 79 overall is episode 10 of its season and is titled The Trial of The Flash.
  Fact 0.37: The Trial of The Flash was directed by Philip Chipera.
  Fact 0.38: The Trial of The Flash was written by Lauren Certo and Kristen Kim.
  Fact 0.39: The Trial of The Flash aired January 16, 2018, with production code T27.13410 and 2.51 million U.S. viewers.
  Fact 0.40: Episode 80 overall is episode 11 of its season and is titled The Elongated Knight Rises.
  Fact 0.41: The Elongated Knight Rises was directed by Alexandra La Roche.
  Fact 0.42: The Elongated Knight Rises was written by Sterling Gates and Thomas Pound.
  Fact 0.43: The Elongated Knight Rises aired January 23, 2018, with production code T27.13411 and 2.12 million U.S. viewers.
  Fact 0.44: Episode 81 overall is episode 12 of its season and is titled Honey, I Shrunk Team Flash.
  Fact 0.45: Honey, I Shrunk Team Flash was directed by Chris Peppe.
  Fact 0.46: Honey, I Shrunk Team Flash was written by Sam Chalsen and Judalina Neira.
  Fact 0.47: Honey, I Shrunk Team Flash aired January 30, 2018, with production code T27.13412 and 2.60 million U.S. viewers.
  Fact 0.48: Episode 82 overall is episode 13 of its season and is titled True Colors.
  Fact 0.49: True Colors was directed by Tara Nicole Weyr.
  Fact 0.50: True Colors was written by Jonathan Butler and Gabriel Garza.
  Fact 0.51: True Colors aired February 6, 2018, with production code T27.13413 and 2.28 million U.S. viewers.
  Fact 0.52: Episode 83 overall is episode 14 of its season and is titled Subject 9.
  Fact 0.53: Subject 9 was directed by Ralph Hemecker.
  Fact 0.54: Subject 9 was written by Mike Alber and Gabe Snyder.
  Fact 0.55: Subject 9 aired February 27, 2018, with production code T27.13414 and 2.12 million U.S. viewers.
  Fact 0.56: Episode 84 overall is episode 15 of its season and is titled Enter Flashtime.
  Fact 0.57: Enter Flashtime was directed by Gregory Smith.
  Fact 0.58: Enter Flashtime was written by Todd Helbing and Sterling Gates.
  Fact 0.59: Enter Flashtime aired March 6, 2018, with production code T27.13415 and 2.04 million U.S. viewers.
  Fact 0.60: Episode 85 overall is episode 16 of its season and is titled Run, Iris, Run.
  Fact 0.61: Run, Iris, Run was directed by Harry Jierjian.
  Fact 0.62: Run, Iris, Run was written by Eric Wallace.
  Fact 0.63: Run, Iris, Run aired March 13, 2018, with production code T27.13416 and 2.09 million U.S. viewers.
  Fact 0.64: Episode 86 overall is episode 17 of its season and is titled Null and Annoyed.
  Fact 0.65: Null and Annoyed was directed by Kevin Smith.
  Fact 0.66: Null and Annoyed was written by Lauren Certo and Kristen Kim.
  Fact 0.67: Null and Annoyed aired April 10, 2018, with production code T27.13417 and 1.82 million U.S. viewers.
  Fact 0.68: Episode 87 overall is episode 18 of its season and is titled Lose Yourself.
  Fact 0.69: Lose Yourself was directed by Hanelle Culpepper.
  Fact 0.70: Lose Yourself was written by Jonathan Butler and Gabriel Garza.
  Fact 0.71: Lose Yourself aired April 17, 2018, with production code T27.13418 and 1.88 million U.S. viewers.
  Fact 0.72: Episode 88 overall is episode 19 of its season and is titled Fury Rogue.
  Fact 0.73: Fury Rogue was directed by Rachel Talalay.
  Fact 0.74: Fury Rogue was written by Joshua V. Gilbert and Jeff Hersh.
  Fact 0.75: Fury Rogue aired April 24, 2018, with production code TBA and 1.90 million U.S. viewers.
  Fact 0.76: Episode 89 overall is episode 20 of its season and is titled Therefore She Is.
  Fact 0.77: Therefore She Is was directed by Rob J. Greenlea.
  Fact 0.78: Therefore She Is was written by Sterling Gates and Thomas Pound.
  Fact 0.79: Therefore She Is aired May 1, 2018, with production code TBA and viewer count TBD.
  Fact 0.80: Episode 90 overall is episode 21 of its season and is titled Harry and the Harrisons.
  Fact 0.81: Harry and the Harrisons was directed by Kevin Mock.
  Fact 0.82: Harry and the Harrisons was written by Judalina Neira and Lauren Certo.
  Fact 0.83: Harry and the Harrisons aired May 8, 2018, with production code TBA and viewer count TBD.
  Fact 0.84: Episode 91 overall is episode 22 of its season and is titled Think Fast.
  Fact 0.85: Think Fast was directed by Viet Nguyen.
  Fact 0.86: Think Fast was written by Sam Chalsen and Kristen Kim.
  Fact 0.87: Think Fast aired May 15, 2018, with production code TBA and viewer count TBD.
  Fact 0.88: Episode 92 overall is episode 23 of its season and is titled We Are the Flash.
  Fact 0.89: The director and writers of We Are the Flash are listed as TBA.
  Fact 0.90: We Are the Flash aired May 22, 2018, with production code TBA and viewer count TBD.

Retrieved items:
<item 1>
List of The Flash episodes
96 2.0 4.96 17 `` Flash Back '' March 29 , 2016 1.3 / 5 3.39 0.9 1.92 2.2 5.31 18 `` Versus Zoom '' April 19 , 2016 1.2 / 4 3.03 0.8 2.03 2.0 5.07 19 `` Back to
Normal '' April 26 , 2016 1.3 / 5 3.39 0.8 1.86 2.1 5.26 20 `` Rupture '' May 3 , 2016 1.3 / 5 3.34 0.8 1.92 2.1 5.25 21 `` The Runaway Dinosaur '' May 10 ,
2016 1.3 / 5 3.52 0.8 1.82 2.1 5.34 22 `` Invincible '' May 17 , 2016 1.3 / 5 3.37 0.9 2.
</item 1>

<item 2>
List of The Flash episodes
25 23 October 4 , 2016 ( 2016 - 10 - 04 ) May 23 , 2017 ( 2017 - 05 - 23 ) 120 3.50 23 October 10 , 2017 ( 2017 - 10 - 10 ) May 22 , 2018 ( 2018 - 05 - 22 ) TBA
TBA Episodes ( edit ) Season 1 ( 2014 -- 15 ) ( edit ) No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers (
millions ) `` Pilot '' David Nutter Story by : Greg Berlanti & Andrew Kreisberg & Geoff Johns Teleplay by : Andrew Kreisberg & Geoff Johns October 7 , 2014 (
2014 - 10 - 07 ) 296648 4.83 Barry Allen , a forensic crime scene assistant for Central City Police Department , is struck by lightning during a storm that is
created after a particle accelerator from S.T.A.R. Labs explodes . In a coma for nine months , Barry awakens in S.T.A.R.
</item 2>

<item 3>
List of The Flash episodes
13415 2.04 85 16 `` Run , Iris , Run '' Harry Jierjian Eric Wallace March 13 , 2018 ( 2018 - 03 - 13 ) T27. 13416 2.09 86 17 `` Null and Annoyed '' Kevin Smith
Lauren Certo & Kristen Kim April 10 , 2018 ( 2018 - 04 - 10 ) T27. 13417 1.82 87 18 `` Lose Yourself '' Hanelle Culpepper Jonathan Butler & Gabriel Garza April
17 , 2018 ( 2018 - 04 - 17 ) T27.
</item 3>

<item 4>
List of The Flash episodes
13406 2.46 76 7 `` Therefore I Am '' David McWhirter Eric Wallace & Thomas Pound November 21 , 2017 ( 2017 - 11 - 21 ) T27. 13407 2.20 77 8 `` Crisis on Earth -
X , Part 3 '' Dermott Downs Story by : Andrew Kreisberg & Marc Guggenheim Teleplay by : Todd Helbing November 28 , 2017 ( 2017 - 11 - 28 ) T27. 13408 2.82 78 9
`` Do n't Run '' Stefan Pleszczynski Sam Chalsen & Judalina Neira December 5 , 2017 ( 2017 - 12 - 05 ) T27. 13409 2.22 79 10 `` The Trial of The Flash '' Philip
Chipera Lauren Certo & Kristen Kim January 16 , 2018 ( 2018 - 01 - 16 ) T27.
</item 4>

<item 5>
List of The Flash episodes
8 8 `` Flash vs. Arrow '' Glen Winter Story by : Greg Berlanti & Andrew Kreisberg Teleplay by : Ben Sokolowski & Brooke Eikmeier December 2 , 2014 ( 2014 - 12 -
02 ) 3J5358 4.34 Eddie proposes a task force to hunt down the Flash . A new metahuman , Roy Bivolo , shows up with the ability to send people into an
uncontrollable rage , and uses his ability to rob a bank . Oliver Queen informs Barry that he and his team are tracking a killer who uses lethal boomerangs .
Barry and Oliver agree to team - up and catch each other 's targets . Barry decides to go after Bivolo by himself . Bivolo uses his abilities on Barry ; but
because of Barry 's powers it makes the effects last longer . Oliver tries to stop Barry , and the two engage in a fight until Wells and Joe use colored strobe
light to reset Barry 's emotional state . Afterward , Barry and Oliver capture Bivolo and place him in the prison at S.T.A.R. Labs .
</item 5>

<item 6>
List of The Flash episodes
Eiling is freed . Iris reveals her feelings for Barry , but states her choice to be with Eddie . Grodd is revealed to be safe and roaming the streets .
Meanwhile , Thawne works on a device that will allow him to return to his own time . He reveals to Eddie , Iris and Barry 's marriage in the future . Later
Thawne completes the device and is revealed to be hiding in a secret chamber inside S.T.A.R. Labs . 22 22 `` Rogue Air '' Doug Aarniokoski Aaron Helbing & Todd
Helbing May 12 , 2015 ( 2015 - 05 - 12 ) 3J5372 3.65 Cisco discovers that Eobard has been supercharging his speed through his wheelchair , which is why he is so
much faster than Barry . The particle accelerator is activated by Eobard , who has managed to repair it . The team is able to find and rescue Eddie , who ends
his relationship with Iris .
</item 6>

<item 7>
List of The Flash episodes
2014 1.4 / 4 3.73 0.9 N / A 2.3 N / A 7 `` Power Outage '' November 25 , 2014 1.4 / 4 3.47 0.9 2.41 2.3 5.88 8 `` Flash vs. Arrow '' December 2 , 2014 1.6 / 5
4.34 1.0 2.31 2.6 6.65 9 `` The Man in the Yellow Suit '' December 9 , 2014 1.5 / 5 4.66 0.9 2.06 2.4 6.72 10 `` Revenge of the Rogues '' January 20 , 2015 1.4
/ 5 3.87 1.0 2.41 2.4 6.27 11 `` The Sound and the Fury '' January 27 , 2015 1.3 / 4 4.08 1.0 2.20 2.3 6.
</item 7>

<item 8>
List of The Flash episodes
2 / 4 3.14 0.8 1.80 2.0 4.94 10 `` Borrowing Problems From the Future '' January 24 , 2017 1.0 / 3 2.72 0.8 1.92 1.8 4.64 11 `` Dead or Alive '' January 31 ,
2017 1.1 / 4 3.06 0.7 1.64 1.8 4.71 12 `` Untouchable '' February 7 , 2017 1.1 / 4 2.91 0.7 1.68 1.8 4.59 13 `` Attack on Gorilla City '' February 21 , 2017 1.0
/ 4 2.78 0.9 1.96 1.9 4.75 14 `` Attack on Central City '' February 28 , 2017 1.1 / 4 2.87 0.8 1.81 1.9 4.68 15 `` The Wrath of Savitar '' March 7 ,
</item 8>

<item 9>
List of The Flash episodes
13401 2.84 71 `` Mixed Signals '' Alexandra La Roche Jonathan Butler & Gabriel Garza October 17 , 2017 ( 2017 - 10 - 17 ) T27. 13402 2.54 72 `` Luck Be a Lady
'' Armen V. Kevorkian Sam Chalsen & Judalina Neira October 24 , 2017 ( 2017 - 10 - 24 ) T27. 13403 2.62 73 `` Elongated Journey Into Night '' Tom Cavanagh
Sterling Gates & Thomas Pound October 31 , 2017 ( 2017 - 10 - 31 ) T27. 13404 1.99 74 5 `` Girls Night Out '' Laura Belsey Lauren Certo & Kristen Kim November 7
, 2017 ( 2017 - 11 - 07 ) T27. 13405 2.38 75 6 `` When Harry Met Harry ... '' Brent Crowell Jonathan Butler & Gabriel Garza November 14 , 2017 ( 2017 - 11 - 14
) T27.
</item 9>

<item 10>
List of The Flash episodes
13410 2.51 80 11 `` The Elongated Knight Rises '' Alexandra La Roche Sterling Gates & Thomas Pound January 23 , 2018 ( 2018 - 01 - 23 ) T27. 13411 2.12 81 12 ``
Honey , I Shrunk Team Flash '' Chris Peppe Sam Chalsen & Judalina Neira January 30 , 2018 ( 2018 - 01 - 30 ) T27. 13412 2.60 82 13 `` True Colors '' Tara Nicole
Weyr Jonathan Butler & Gabriel Garza February 6 , 2018 ( 2018 - 02 - 06 ) T27. 13413 2.28 83 14 `` Subject 9 '' Ralph Hemecker Mike Alber & Gabe Snyder February
27 , 2018 ( 2018 - 02 - 27 ) T27. 13414 2.12 84 15 `` Enter Flashtime '' Gregory Smith Todd Helbing & Sterling Gates March 6 , 2018 ( 2018 - 03 - 06 ) T27.
</item 10>
=== END ITEM id=659c5607d04d9678 ===

=== ITEM id=28a3fd9eff217ebe ===
Gold sentences and facts:
Sentence 0: A. planci has a very wide Indo - Pacific distribution . It is perhaps most common in Australia , but can occur at tropical and subtropical latitudes from the Red Sea and the east African coast across the Indian Ocean , and across the Pacific Ocean to the west coast of Central America . It occurs where coral reefs or hard coral communities occur in this region .
  Fact 0.0: A. planci has a very wide Indo-Pacific distribution.
  Fact 0.1: A. planci is perhaps most common in Australia.
  Fact 0.2: A. planci can occur at tropical and subtropical latitudes from the Red Sea.
  Fact 0.3: A. planci can occur at tropical and subtropical latitudes from the east African coast.
  Fact 0.4: A. planci can occur across the Indian Ocean.
  Fact 0.5: A. planci can occur across the Pacific Ocean to the west coast of Central America.
  Fact 0.6: A. planci occurs where coral reefs or hard coral communities occur in this region.

Retrieved items:
<item 1>
Crown-of-thorns starfish
The spines , which are brittle , may also break off and become embedded in the tissue where they must be removed surgically . Saponins seem to occur throughout
the lifecycle of the crown - of - thorns starfish . The saponins in the eggs are similar to those in the adult tissues , and presumably these carry over to the
larvae . The mouthing behaviour of predators of juvenile starfish with rejection suggests the juveniles contain saponins . Behaviour ( edit ) Juveniles
concealed under coral rubble Feeding scars of white coral skeleton Feeding on branching Acropora coral Starfish ' competing ' for remaining live coral The adult
crown - of - thorns is a carnivorous predator that usually preys on reef coral polyps . It climbs onto a section of living coral colony using the large number
of tube feet on its oral surface and flexible body . It fits closely to the surface of the coral , even the complex surfaces of branching corals . It then
extrudes its stomach out through its mouth over the surface to virtually its own diameter . The stomach surface secretes digestive enzymes that allow the
starfish to absorb nutrients from the liquefied coral tissue .
</item 1>

<item 2>
Crown-of-thorns starfish
This article 's use of external links may not follow Wikipedia 's policies or guidelines . Please improve this article by removing excessive or inappropriate
external links , and converting useful links where appropriate into footnote references . ( March 2016 ) ( Learn how and when to remove this template message )
An overview of the crown - of - thorns starfish as observed on the Great Barrier Reef Current status of crown - of - thorns starfish on Australia 's Great
Barrier Reef History of outbreaks of crown - of - thorns starfish on Australia 's Great Barrier Reef since 1986 ( Animation ) Recent information on crown - of -
thorns starfish on Australia 's Great Barrier Reef Controlling crown - of - thorns starfish Crown - of - thorn outbreak simulation Microdocs : Crown - of -
thorns Acanthaster planci expedition 1969 to Eastern Caroline Islands An infographic relating to the crown - of - thorns starfish in the Great Barrier Reef
Crown of Thorns starfish 1971 Fathom magazine ( Australia ) Taxon identifiers Wd : Q26634 ADW : Acanthaster_planci ARKive : acanthaster - planci BioLib :
</item 2>

<item 3>
Crown-of-thorns starfish
1365 - 2486.2006. 01252. x . Jump up ^ Wilson , SK ; Dolman , AM ; Cheal , AJ ; Emslie , MJ Pratchett ; et al. ( 2009 ) . `` Maintenance of fish diversity on
disturbed coral reefs '' . Coral reefs. 28 ( 1 ) : 3 -- 14 . Bibcode : 2009CorRe ... 28 ... 3W . doi : 10.1007 / s00338 - 008 - 0431 - 2 . Jump up ^ Birkeland
and Lucas ( 1990 ) . Acanthaster planci : Major Management Problem of Coral Reefs . CRC Press . pp. 36 -- 40 . ISBN 0 - 8493 - 6599 - 6 . ^ Jump up to : Moran ,
PJ ( 1986 ) . `` The Acanthaster phenomenon '' . Oceanogr . Mar. Biol. Annu. Rev. 24 : 379 -- 480 .
</item 3>

<item 4>
Crown-of-thorns starfish
However , historic records of distribution patterns and numbers are hard to come by , as SCUBA technology , necessary to conduct population censuses , had only
been developed in the previous few decades . To prevent overpopulation of crown - of - thorns causing widespread destruction to coral reef habitats , humans
have implemented a variety of control measures . Manual removals have been successful , but are relatively labour - intensive . Injecting sodium bisulphate into
the starfish is the most efficient measure in practice . Sodium bisulphate is deadly to crown - of - thorns , but it does not harm the surrounding reef and
oceanic ecosystems . To control areas of high infestations , teams of divers have had kill rates of up to 120 per hour per diver . The practice of dismembering
them was shown to have a kill rate of 12 per hour per diver and the diver performing this test was spiked three times . Therefore , it is for this reason and
not rumours that they might be able to regenerate that dismembering is not recommended . An even more labour - intensive route , but less risky to the diver ,
is to bury them under rocks or debris .
</item 4>

<item 5>
Crown-of-thorns starfish
Its prehensile ability arises from the two rows of numerous tube feet that extend to the tip of each arm . In being multiple - armed , it has lost the five-fold
symmetry ( pentamerism ) typical of starfish , although it begins its life cycle with this symmetry . Adult crown - of - thorns starfish normally range in size
from 25 to 35 cm ( 9.8 to 13.8 in ) . They have up to 21 arms . Although the body of the crown of thorns has a stiff appearance , it is able to bend and twist
to fit around the contours of the corals on which it feeds . The underside of each arm has a series of closely fitting plates which form a groove and extend in
rows to the mouth . They are usually of subdued colours , pale brown to grey - green , but they may be garish with bright warning colours in some parts of their
wide range . The long , sharp spines on the sides of the starfish 's arms and upper ( aboral ) surface resemble thorns and create a crown - like shape , giving
the creature its name .
</item 5>

<item 6>
Crown-of-thorns starfish
ARKive : acanthaster - planci BioLib : 422188 EoL : 598484 Fossilworks : 100993 GBIF : 2271208 iNaturalist : 50915 ITIS : 157194 NCBI : 133434 WoRMS : 213289
NDL : 01030270 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crown-of-thorns_starfish&oldid=814983736 '' Categories : Acanthasteridae Fauna of
Western Australia Animals described in 1758 Invasive echinoderm species Hidden categories : All articles with dead external links Articles with dead external
links from September 2010 CS1 maint : Multiple names : authors list CS1 errors : external links Articles needing more detailed references Articles with '
species ' microformats All articles with unsourced statements Articles with unsourced statements from March 2016 Wikipedia external links cleanup from March
2016 Wikipedia spam cleanup from March 2016 Talk Contents About Wikipedia Wikispecies Afrikaans Azərbaycanca Български Cebuano Čeština Deutsch Español Français
한국어
</item 6>

<item 7>
Crown-of-thorns starfish
From the surveys of many reef locations throughout the starfish 's distribution large abundances of Acanthaster can be categorised as : Primary outbreaks where
there are abrupt population increases of at least two magnitudes that can not be explained by the presence of a previous outbreak . Secondary outbreaks that can
plausibly be related to previous outbreaks through the reproduction of a previous cohort of the starfish . These may appear as recruits to reefs down current
from an existing outbreak population . Chronic situations where there is a persistent moderate to high density population at a reef location where the coral is
sparse due to persistent feeding by the starfish . The Great Barrier Reef ( GBR ) is the most outstanding coral reef system in the world because of its great
length , number of individual reefs and species diversity . When high densities of Acanthaster which were causing heavy mortality of coral were first seen about
Green Island , off Cairns , in 1960 -- 65 , there was considerable alarm .
</item 7>

<item 8>
Crown-of-thorns starfish
An appraisal of the evidence '' . Marine Pollution Bulletin . 51 ( 1 -- 4 ) : 266 -- 78 . doi : 10.1016 / j. marpolbul. 2004.10. 035 . PMID 15757727 . Jump up ^
Fabricius , K.E. ; Okaji , K. ; De'Ath , G. ( 2010 ) . `` Three lines of evidence to link outbreaks of the crown - of - thorns seastar Acanthaster planci to the
release of larval food limitation '' . Coral Reefs. 29 ( 3 ) : 593 -- 605 . Bibcode : 2010CorRe ... 29 ... 593F . doi : 10.1007 / s00338 - 010 - 0628 - z . Jump
up ^ Kaufman , MG ; Goodfriend , W ; Kohler - Garrigan , A ; Walker , ED ; Klug , MJ ( 2002 ) .
</item 8>

<item 9>
Crown-of-thorns starfish
In the classic pattern for echinoderms , the bilaterally symmetrical larva is replaced by a pentamerously symmetrical stage at metamorphosis , with the latter
's body axis bearing no relationship to that of the larva . Thus the newly metamorphosed starfish are five - armed and are 0.4 -- 1 mm diameter . ( Note the
size of the tube feet relative to the size of the animal . ) They feed on the thin coating layers of hard encrusting algae ( coralline algae ) on the undersides
of dead coral rubble and other concealed surfaces . They extend their stomach over the surface of the encrusting algae and digest the tissue , as in the feeding
by larger crown - of - thorns starfish on hard corals . The living tissue of the encrusting algae is approximately pink to dark red and feeding by these early
juveniles results in white scars on the surface of the algae ( photograph ) . During the next months , the juveniles grow and add arms and associated
madreporites in the pattern described by Yamaguchi until the adult numbers is attained 5 -- 7 months after metamorphosis .
</item 9>

<item 10>
Crown-of-thorns starfish
The spines are stiff and very sharp , and readily pierce through soft surfaces . Despite the battery of sharp spines on the aboral surface and blunt spines on
the oral surface , the crown - of - thorns starfish 's general body surface is membranous and soft . When the starfish is removed from the water , the body
surface ruptures and the body fluid leaks out , so the body collapses and flattens . The spines bend over and flatten , as well . They recover their shape when
reimmersed , if they are still alive . Taxonomy ( edit ) Family ( edit ) The family Acanthasteridae is monogeneric ; its position within the Asteroides is
unsettled . It is generally recognised as a distinctly isolated taxon . Recently , Blake concluded from comparative morphology studies of Acanthaster planci
that it has strong similarities with various members of the Oreasteridae . He transferred Acanthasteridae from the Spinulosida to the Valvatida and assigned it
a position near to the Oreasteridae , from which it appears to be derived .
</item 10>

<item 11>
Crown-of-thorns starfish
The starfish show preferences between the hard corals on which they feed . They tend to feed on branching corals and table - like corals , such as Acropora
species , rather than on more rounded corals with less exposed surface area , such as Porites species . Avoidance of Porites and some other corals may also be
due to resident bivalve molluscs and polychaete worms in the surface of the coral which discourage the starfish . Similarly , some symbionts , such as small
crabs , living within the complex structures of branching corals , may ward off the starfish as it seeks to spread its stomach over the coral surface . In reef
areas of low densities of hard coral , reflecting the nature of the reef community or due to feeding by high density crown - of - thorns , the starfish may be
found feeding on soft corals ( Alcyonacea ) . The starfish are cryptic in behavior during their first two years , emerging at night to feed . They usually
remain so as adults when solitary . The only evidence of a hidden individual may be white feeding scars on adjacent coral .
</item 11>

<item 12>
Crown-of-thorns starfish
ISBN 978 - 0 - 412 - 03541 - 8 . Jump up ^ Caso , M.J. ( 1974 ) . `` External morphology of Acanthaster planci ( Linnaeus ) '' . Journal of the Marine
Biological Associataion of India . 16 ( 1 ) : 83 -- 93 . Jump up ^ `` Crown of Thorns Starfish ( Acanthaster Planci ) . '' Crown of Thorns Starfish Videos ,
Photos and Facts . Web . 5 November 2014 . < http://www.arkive.org/crown-of-thorns-starfish/acanthaster-planci/ > . Jump up ^ Shedd , John G. ( 2006 ) . ``
Crown of Thorns Sea Star '' . Shedd Aquarium . Archived from the original on 2014 - 02 - 22 . Retrieved 2013 - 06 - 29 . ^ Jump up to : Lucas , J.S. ; Jones ,
M.M. ( 1976 ) .
</item 12>

<item 13>
Crown-of-thorns starfish
Crown - of - thorns starfish - wikipedia Crown - of - thorns starfish Jump to : navigation , search Crown - of - thorns starfish Scientific classification
Kingdom : Animalia Phylum : Echinodermata Class : Asteroidea Order : Valvatida Family : Acanthasteridae Genus : Acanthaster Species : Acanthaster planci
Binomial name Acanthaster planci ( Linnaeus , 1758 ) The crown - of - thorns starfish , Acanthaster planci , is a large , multiple - armed starfish that usually
preys upon hard , or stony , coral polyps ( Scleractinia ) . The crown - of - thorns starfish receives its name from venomous thorn - like spines that cover its
upper surface , resembling the biblical crown of thorns . It is one of the largest starfish in the world . A. planci has a very wide Indo - Pacific distribution
.
</item 13>

<item 14>
Crown-of-thorns starfish
This leaves a white scar of coral skeleton which is rapidly infested with filamentous algae . An individual starfish can consume up to 6 square metres ( 65 sq
ft ) of living coral reef per year . In a study of feeding rates on two coral reefs in the central Great Barrier Reef region , large starfish ( 40 cm and
greater diameter ) killed about 61 cm2 / day in winter and 357 -- 478 cm2 / day in summer . Smaller starfish , 20 -- 39 cm , killed 155 and 234 cm2 / day in the
equivalent seasons . The area killed by the large starfish is equivalent to about 10 m ( 110 sq ft ) from these observations . Differences in feeding and
locomotion rates between summer and winter reflect the fact that the crown - of - thorns , like all marine invertebrates , is a poikilotherm whose body
temperature and metabolic rate are directly affected by the temperature of the surrounding water . In tropical coral reefs , crown - of - thorns specimens reach
mean locomotion rates of 35 cm / min , which explains how outbreaks can damage large reef areas in relatively short periods .
</item 14>

<item 15>
Crown-of-thorns starfish
At low densities ( 1 to perhaps 30 / hectare ) the rate at which coral is being preyed upon by the starfish , is less than the growth rate of the coral , i.e.
the surface area of living coral is increasing . The starfish may , however , influence the coral community structure . Because the starfish do n't feed
indiscriminately they may cause a distribution of coral species and colony sizes that differs from a pattern without them . This is evident by comparison of
coral reefs where A. planci has n't been found to the more typical reefs with A. planci . Some ecologists suggest that the starfish has an important and active
role in maintaining coral reef biodiversity , driving ecological succession . Before overpopulation became a significant issue , crown - of - thorns prevented
fast - growing coral from overpowering the slower growing coral varieties . At high densities ( ' outbreaks ' , ' plagues ' ) , which may be defined as when the
starfish are too abundant for the coral food supply , coral cover goes into decline . The starfish must broaden their diet from their preferred species , colony
size and shape .
</item 15>

<item 16>
Crown-of-thorns starfish
00775630.167. 1 . Jump up ^ Kenchington , R ( 1978 ) . `` The crown - of - thorns crisis in Australia : A retrospective analysis '' . Environmental
Conservation. 5 ( 1 ) : 11 -- 20 . doi : 10.1017 / s0376892900005191 . Jump up ^ James , Peter ( 1976 ) . Requiem for the Reef . Brisbane : Foundation Press .
ISBN 0 - 9597383 - 0 - 4 . Jump up ^ Brown , and Willey ( 1972 ) . Crown of Thorns : The Death of the Great Barrier Reef ? . Angus and Robertson . ISBN 0 - 207
- 12390 - X . Jump up ^ Reichelt , RE ; Bradbury , RH ; Moran , P J. ( 1990 ) . `` The crown - of - thorns starfish , Acanthaster planci , on the Great Barrier
Reef '' . Mathematical and Computer Modelling.
</item 16>

<item 17>
Crown-of-thorns starfish
Bibcode : 2008CorRe ... 27 ... 581B . doi : 10.1007 / s00338 - 008 - 0364 - 9 . Jump up ^ Bos AR ; B Mueller ; GS Gumanao ( 2011 ) . `` Feeding biology and
symbiotic relationships of the Corallimorpharian Paracorynactis hoplites ( Anthozoa : Hexacorallia ) '' . The Raffles Bulletin of Zoology. 59 ( 2 ) : 245 -- 250
. Jump up ^ Birkeland , C. ; J.S. Lucas ( 1990 ) . Acanthaster planci : Major Management Problem of Coral Reefs . Boca Raton , Florida : CRC Press . p. 63 . ^
Jump up to : Bos , Arthur R. ; Gumanao , Girley S. ; Mueller , Benjamin ; Saceda - Cardoza , Marjho M.E. ( 2013 ) . `` Management of crown - of - thorns sea
star ( Acanthaster planci L . )
</item 17>

<item 18>
Crown-of-thorns starfish
The juveniles were found in a variety of habitats where they were highly concealed : under coral blocks and rubble in the boulder zone of the exposed reef front
; on dead bases of Acropora species in more sheltered areas ; in narrow spaces within the reef crest ; and on the fore - reef slope to depths of 8 m . Growth
rates on Suva Reef were found to be 2.6 , 16.7 and 5.3 mm / month increase in diameter in the pre-coral feeding , early coral feeding and adult phases ,
respectively . This is in accord with the sigmoidal pattern of size versus age observed in laboratory studies , i.e. slow initial growth , a phase of very rapid
growth beginning at coral feeding and tapering off of growth after the starfish reaches sexual maturity . In reefs in the Philippines , female and male
specimens matured at 13 and 16 cm respectively . Stump identified bands in the upper surface spines of A. planci and attributed these to annual growth bands .
</item 18>

<item 19>
Crown-of-thorns starfish
It occurs where coral reefs or hard coral communities occur in this region . Contents ( hide ) 1 Description 2 Taxonomy 2.1 Family 2.2 Genus and species 2.3
Genetic studies 3 Biology 3.1 Toxins 3.2 Behaviour 3.3 Predators 4 Life - cycle 4.1 Gametes and embryos 4.2 Larval stages 4.3 Metamorphosis , development and
growth 4.4 Field observations of life - cycle 5 Ecology 5.1 Ecological impact on reefs 5.2 Population outbreaks 5.3 Causes of population outbreaks 6 Population
control 7 References 8 External links Description ( edit ) Unusual brightly coloured crown - of - thorns starfish , Thailand The body form of the crown - of -
thorns starfish is fundamentally the same as that of a typical starfish , with a central disk and radiating arms . Its special traits , however , include being
disc - shaped , multiple - armed , flexible , prehensile , and heavily spined , and having a large ratio of stomach surface to body mass .
</item 19>

<item 20>
Crown-of-thorns starfish
The only evidence of a hidden individual may be white feeding scars on adjacent coral . However , their behavior changes under two circumstances : During the
breeding season , which is typically during early to midsummer , the starfish may gather together high on a reef and synchronously release gametes to achieve
high levels of egg fertilisation . This pattern of synchronised spawning is not at all unique , but it is very common amongst marine invertebrates that do not
copulate . Solitary spawning gives no opportunity for fertilisation of eggs and wastes gametes and evidence exists of a spawning pheromone that causes the
starfish to aggregate and release gametes synchronously . When the starfish are at high densities , they may move day and night , competing for living coral .
Predators ( edit ) A Triton 's trumpet ( Charonia tritonis ) , one of the main predators of A. planci . The elongated sharp spines covering nearly the entire
upper surface of the crown - of - thorns serve as a mechanical defense against large predators . It also has a chemical defense .
</item 20>
=== END ITEM id=28a3fd9eff217ebe ===
