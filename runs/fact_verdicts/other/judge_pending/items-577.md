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

=== ITEM id=5273d60e23c49489 ===
Gold sentences and facts:
Sentence 0: Much of the humus in most soils has persisted for more than 100 years , rather than having been decomposed into CO , and can be regarded as stable ; this organic matter has been protected from decomposition by microbial or enzyme action because it is hidden ( occluded ) inside small aggregates of soil particles , or tightly sorbed or complexed ) to clays . Most humus that is not protected in this way is decomposed within 10 years and can be regarded as less stable or more labile . Stable humus contributes few plant - available nutrients in soil , but it helps maintain its physical structure . A very stable form of humus is formed from the slow oxidation of soil carbon after the incorporation of finely powdered charcoal into the topsoil . This process is speculated to have been important in the formation of the very fertile Amazonian terra preta do Indio .
  Fact 0.0: Much of the humus in most soils has persisted for more than 100 years rather than having been decomposed into CO.
  Fact 0.1: The long-persisting humus in most soils can be regarded as stable.
  Fact 0.2: Much of the humus in most soils has been protected from decomposition by microbial or enzyme action.
  Fact 0.3: Protected humus is hidden (occluded) inside small aggregates of soil particles, or is tightly sorbed or complexed to clays.
  Fact 0.4: Most humus that is not protected in this way is decomposed within 10 years.
  Fact 0.5: Humus that is not protected in this way can be regarded as less stable or more labile.
  Fact 0.6: Stable humus contributes few plant-available nutrients in soil.
  Fact 0.7: Stable humus helps maintain the physical structure of soil.
  Fact 0.8: A very stable form of humus is formed from the slow oxidation of soil carbon after finely powdered charcoal is incorporated into the topsoil.
  Fact 0.9: The formation of the very stable humus from charcoal is speculated to have been important in the formation of the very fertile Amazonian terra preta do Indio.

Retrieved items:
<item 1>
Humus
; Façanha , A.R. ( 2013 ) . `` Plant physiology as affected by humified organic matter '' . Theoretical and Experimental Plant Physiology. 25 : 13 -- 25 . doi :
10.1590 / S2197 - 00252013000100003 . Retrieved 30 August 2014 . Jump up ^ Olness , A. ; Archer , D. ( 2005 ) . `` Effect of organic carbon on available water
in soil '' . Soil Science . 170 : 90 -- 101 . doi : 10.1097 / 00010694 - 200502000 - 00002 . Jump up ^ Effect of Organic Carbon on Available Water in Soil :
Soil Science Jump up ^ Kikuchi , R ( 2004 ) . `` Deacidification effect of the litter layer on forest soil during snowmelt runoff : laboratory experiment and
its basic formularization for simulation modeling '' . Chemosphere. 54 ( 8 ) : 1163 -- 1169 . doi : 10.1016 / j. chemosphere. 2003.10.
</item 1>

<item 2>
Humus
See also ( edit ) Biochar Biomass Biotic material Detritus Glomalin Humic acid Immobilization ( soil science ) Mineralization ( soil science ) Mycorrhizal fungi
and soil carbon storage Organic matter Plant litter Soil horizon Soil organic matter Soil science Terra preta References ( edit ) Jump up ^ `` Humus . ''
Dictionary.com Unabridged , version 1.1 . Random House , Inc. , 23 Sep 2008 , in ( 1 ) . Jump up ^ Whitehead , D.C. ; Tinsley , J. ( 1963 ) . `` The
biochemistry of humus formation '' . Journal of the Science of Food and Agriculture . 14 ( 12 ) : 849 -- 857 . doi : 10.1002 / jsfa. 2740141201 . Retrieved 26
July 2014 . Jump up ^ `` Humus . '' Encyclopaedia Britannica . Encyclopaedia Britannica Online . Encyclopaedia Britannica Inc. , 2011 . Accessed 24 Nov 2011 .
</item 2>

<item 3>
Humus
Humus has a characteristic black or dark brown color and is an accumulation of organic carbon . Besides the three major soil horizons of ( A ) surface / topsoil
, ( B ) subsoil , and ( C ) substratum , some soils have an organic horizon ( O ) on the very surface . Hard bedrock ( R ) is not in a strict sense soil . In
soil science , humus ( derived in 1790 -- 1800 from the Latin humus for earth , ground ) denominates the fraction of soil organic matter that is amorphous and
without the `` cellular cake structure characteristic of plants , micro-organisms or animals . '' Humus significantly affects the bulk density of soil and
contributes to its retention of moisture and nutrients . In agriculture , `` humus '' sometimes also is used to describe mature or natural compost extracted
from a woodland or other spontaneous source for use as a soil conditioner . It is also used to describe a topsoil horizon that contains organic matter ( humus
type , humus form , humus profile ) . Humus is the dark organic matter that forms in soil when dead plant and animal matter decays .
</item 3>

<item 4>
Humus
Plant remains , including those that animals digested and excreted , contain organic compounds : sugars , starches , proteins , carbohydrates , lignins , waxes
, resins , and organic acids . Decay in the soil begins with the decomposition of sugars and starches from carbohydrates , which decompose easily as
detritivores initially invade the dead plant organs , while the remaining cellulose and lignin decompose more slowly . Simple proteins , organic acids ,
starches , and sugars decompose rapidly , while crude proteins , fats , waxes , and resins remain relatively unchanged for longer periods of time . Lignin ,
which is quickly transformed by white - rot fungi , is one of the primary precursors of humus , together with by - products of microbial and animal activity .
The humus produced by humification is thus a mixture of compounds and complex biological chemicals of plant , animal , or microbial origin that has many
functions and benefits in soil . Some judge earthworm humus ( vermicompost ) to be the optimal organic manure .
</item 4>

<item 5>
Humus
Humus has many nutrients that improve the health of soil , nitrogen being the most important . The ratio of carbon to nitrogen ( C : N ) of humus is 10 : 1 .
Contents ( hide ) 1 Description 2 Humification 3 Stability 4 Horizons 5 Benefits of soil organic matter and humus 6 See also 7 References 8 External links
Description ( edit ) It is difficult to define humus precisely because it is a very complex substance which is not fully understood . Humus is different from
decomposing soil organic matter . The latter looks rough and has visible remains of the original plant or animal matter . Fully humified humus , on the contrary
, has a uniformly dark , spongy , and jelly - like appearance , and is amorphous ; it may gradually decompose over several years or persist for millennia . It
has no determinate shape , structure , or quality . However , when examined under a microscope , humus may reveal tiny plant , animal , or microbial remains
that have been mechanically , but not chemically , degraded . This suggests an ambiguous boundary between humus and soil organic matter .
</item 5>

<item 6>
Humus
Most soils have three major horizons : the surface horizon ( A ) , the subsoil ( B ) , and the substratum ( C ) . Some soils have an organic horizon ( O ) on
the surface , but this horizon can also be buried . The master horizon ( E ) is used for subsurface horizons that have significantly lost minerals ( eluviation
) . Bedrock , which is not soil , uses the letter R . Benefits of soil organic matter and humus ( edit ) The importance of chemically stable humus is thought by
some to be the fertility it provides to soils in both a physical and chemical sense , though some agricultural experts put a greater focus on other features of
it , such as its ability to suppress disease . It helps the soil retain moisture by increasing microporosity , and encourages the formation of good soil
structure . The incorporation of oxygen into large organic molecular assemblages generates many active , negatively charged sites that bind to positively
charged ions ( cations ) of plant nutrients , making them more available to the plant by way of ion exchange . Humus allows soil organisms to feed and reproduce
, and is often described as the `` life - force '' of the soil .
</item 6>

<item 7>
Humus
( 2002 ) . `` Estimation of field capacity and moisture retention based on regression analysis involving chemical and physical properties in Alfisols and
Ultisols of the state of Rio de Janeiro '' . Communications in Soil Science and Plant Analysis . 33 ( 13 -- 14 ) : 2037 -- 2055 . doi : 10.1081 / CSS -
120005747 . Jump up ^ Hempfling , R. ; Schulten , H.R. ; Horn , R. ( 1990 ) . `` Relevance of humus composition to the physical / mechanical stability of
agricultural soils : a study by direct pyrolysis - mass spectrometry '' . Journal of Analytical and Applied Pyrolysis. 17 ( 3 ) : 275 -- 281 . doi : 10.1016 /
0165 - 2370 ( 90 ) 85016 - G . Jump up ^ Soil Development : Soil Properties Archived 28 November 2012 at the Wayback Machine . ^ Jump up to : Szalay , A ( 1964
) .
</item 7>

<item 8>
Humus
42 ( 13 ) : 4946 -- 4951 . Bibcode : 2008EnST ... 42.4946 H . doi : 10.1021 / es800072c . PMID 18678031 . External links ( edit ) Find more aboutHumusat
Wikipedia 's sister projects Definitions from Wiktionary Quotations from Wikiquote Jerzy Weber . `` Types of humus in soils '' . Agricultural University of
Wroclaw , Poland . Retrieved 2013 - 12 - 12 . Wershaw , R.L. `` Evaluation of conceptual models of natural organic matter ( humus ) from a consideration of the
chemical and biochemical processes of humification '' ( PDF ) . pubs.usgs.gov . USGS . Retrieved 14 March 2016 . IHSS . `` What are Humic Substances ? '' .
International Humic Substances Society . Retrieved 19 February 2018 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Humus&oldid=836895980 ''
Categories : Composting Soil improvers
</item 8>

<item 9>
Humus
; Lundberg , J. ( 1995 ) . `` The humus profile - concept , class and reality '' . Geoderma. 40 : 17 -- 36 . doi : 10.1016 / 0016 - 7061 ( 87 ) 90011 - 5 . Jump
up ^ Di Giovanni1 , C. ; Disnar , J.R. ; Bichet , V. ; Campy , M. ( 1998 ) . `` Sur la présence de matières organiques mésocénozoïques dans des humus actuels (
bassin de Chaillexon , Doubs , France ) '' . Comptes Rendus de l'Académie des Sciences , Série IIA. 326 : 553 -- 559 . doi : 10.1016 / S1251 - 8050 ( 98 ) 80206
- 1 . Jump up ^ Nicolas Bernier and Jean - François Ponge ( 1994 ) . `` Humus form dynamics during the sylvogenetic cycle in a mountain spruce forest '' ( PDF )
.
</item 9>

<item 10>
Humus
x . ^ Jump up to : Vreeken - Buijs , M.J. ; Hassink , J. ; Brussaard , L. ( 1998 ) . `` Relationships of soil microarthropod biomass with organic matter and
pore size distribution in soils under different land use '' . Soil Biology and Biochemistry . 30 : 97 -- 106 . doi : 10.1016 / S0038 - 0717 ( 97 ) 00064 - 3 .
Jump up ^ Eyheraguibel , B. ; Silvestrea , J. Morard ( 2008 ) . `` Effects of humic substances derived from organic waste enhancement on the growth and mineral
nutrition of maize '' . Bioresource Technology . 99 : 4206 -- 4212 . doi : 10.1016 / j. biortech. 2007.08. 082 . Jump up ^ Zandonadi , D.B. ; Santos , M.P. ;
Busato , J.G. ; Peres , L.E.P. ; Façanha , A.R. ( 2013 ) .
</item 10>

<item 11>
Humus
doi : 10.1111 / j. 1365 - 2486.2012. 02665. x . Retrieved 30 August 2014 . Jump up ^ Oades , J.M. ( 1984 ) . `` Soil organic matter and structural stability :
mechanisms and implications for management '' . Plant and soil . 76 : 319 -- 337 . doi : 10.1007 / BF02205590 . Retrieved 30 August 2014 . Jump up ^ Lehmann ,
J. , Kern , D.C. , Glaser , B. , Woods , W.I. , 2004 . Amazonian Dark Earths : origin , properties , management . Springer , 523 pp. ISBN 978 - 1 - 4020 - 1839
- 8 Jump up ^ Hargitai , L ( 1993 ) . `` The soil of organic matter content and humus quality in the maintenance of soil fertility and in environmental
protection '' . Landscape and Urban Planning . 27 ( 2 -- 4 ) : 161 -- 167 .
</item 11>

<item 12>
Humus
^ Jump up to : Szalay , A ( 1964 ) . `` Cation exchange properties of humic acids and their importance in the geochemical enrichment of UO2++ and other cations
'' . Geochimica et Cosmochimica Acta. 28 : 1605 -- 1614 . doi : 10.1016 / 0016 - 7037 ( 64 ) 90009 - 2 . ^ Jump up to : Elo , S. ; Maunuksela , L. ; Salkinoja -
Salonen , M. ; Smolander , A. ; Haahtela , K. ( 2006 ) . `` Humus bacteria of Norway spruce stands : plant growth promoting properties and birch , red fescue
and alder colonizing capacity '' . FEMS Microbiology Ecology. 31 : 143 -- 152 . doi : 10.1111 / j. 1574 - 6941.2000. tb00679. x . ^ Jump up to : Vreeken - Buijs
, M.J.
</item 12>

<item 13>
Humus
Humus is a colloidal substance and increases the cation exchange capacity of soil , hence its ability to store nutrients by chelation . While these nutrient
cations are available to plants , they are held in the soil and prevented from being leached by rain or irrigation . Humus can hold the equivalent of 80 -- 90 %
of its weight in moisture , and therefore increases the soil 's capacity to withstand drought . The biochemical structure of humus enables it to moderate , i.e.
buffer , excessive acidic or alkaline soil conditions . During humification , microbes secrete sticky , gum - like mucilages ; these contribute to the crumby
structure ( tilth ) of the soil by adhering particles together and allowing greater aeration of the soil . Toxic substances such as heavy metals and excess
nutrients can be chelated , i.e. , bound to the organic molecules of humus , and so prevented from leaching away . The dark , usually brown or black , color of
humus helps to warm cold soils in Spring .
</item 13>

<item 14>
Humus
Organic Geochemistry. 23 : 1023 -- 1028 . doi : 10.1016 / 0146 - 6380 ( 95 ) 00094 - 1 . Jump up ^ Muscoloa , A. ; Bovalob , F. ; Gionfriddob , F. ; Nardi , S.
( 1999 ) . `` Earthworm humic matter produces auxin - like effects on Daucus carota cell growth and nitrate metabolism '' . Soil Biology and Biochemistry . 31 :
1303 -- 1311 . doi : 10.1016 / S0038 - 0717 ( 99 ) 00049 - 8 . Jump up ^ Vermiculture Jump up ^ Dungait , J.A. ; Hopkins , D.W. ; Gregory , A.S. ; Whitmore ,
A.P. ( 2012 ) . `` Soil organic matter turnover is governed by accessibility not recalcitrance '' ( PDF ) . Global Change Biology . 18 ( 6 ) : 1781 -- 1796 .
doi : 10.1111 / j.
</item 14>

<item 15>
Humus
Stability ( edit ) Much of the humus in most soils has persisted for more than 100 years , rather than having been decomposed into CO , and can be regarded as
stable ; this organic matter has been protected from decomposition by microbial or enzyme action because it is hidden ( occluded ) inside small aggregates of
soil particles , or tightly sorbed or complexed ) to clays . Most humus that is not protected in this way is decomposed within 10 years and can be regarded as
less stable or more labile . Stable humus contributes few plant - available nutrients in soil , but it helps maintain its physical structure . A very stable
form of humus is formed from the slow oxidation of soil carbon after the incorporation of finely powdered charcoal into the topsoil . This process is speculated
to have been important in the formation of the very fertile Amazonian terra preta do Indio . Horizons ( edit ) Humus has a characteristic black or dark brown
color and is organic due to an accumulation of organic carbon . Soil scientists use the capital letters O , A , B , C , and E to identify the master horizons ,
and lowercase letters for distinctions of these horizons .
</item 15>

<item 16>
Humus
This suggests an ambiguous boundary between humus and soil organic matter . While distinct , humus is an integral part of soil organic matter . Humification (
edit ) Microorganisms decompose a large portion of the soil organic matter into inorganic minerals that the roots of plants can absorb as nutrients . This
process is termed `` mineralization '' . In this process , nitrogen ( nitrogen cycle ) and the other nutrients ( nutrient cycle ) in the decomposed organic
matter are recycled . Depending on the conditions in which the decomposition occurs , a fraction of the organic matter does not mineralize , and instead is
transformed by a process called `` humification '' into concatenations of organic polymers . Because these organic polymers are resistant to the action of
microorganisms , they are stable , and constitute humus . This stability implies that humus integrates into the permanent structure of the soil , thereby
improving it . Humification can occur naturally in soil or artificially in the production of compost . Organic matter is humified by a combination of
saprotrophic fungi , bacteria , microbes and animals such as earthworms , nematodes , protozoa , and arthropods .
</item 16>

<item 17>
Humus is the dark, amorphous fraction of soil organic matter formed as microbes and soil animals transform dead plant and animal material. It can persist for
decades to millennia, especially when protected within soil aggregates or bound to clay. Humus improves soil structure and aeration, holds water and nutrients,
increases cation-exchange capacity, buffers acidity, and supports soil life. It is associated with the organic-rich surface horizon and is sometimes used to
mean mature compost.
</item 17>

<item 18>
Humus
Soil Biology and Biochemistry . 26 ( 2 ) : 183 -- 220 . doi : 10.1016 / 0038 - 0717 ( 94 ) 90161 - 9 . Jump up ^ Humintech ® Definition Of Soil Organic Matter &
Humic Acids Based Products Jump up ^ Brady , N.C. ; Weil , R.R. ( 1999 ) . The nature and properties of soils . Upper Saddle River , N.J. : Prentice Hall , Inc
. Jump up ^ Soil biology Jump up ^ Berg , B. , McClaugherty , C. , 2007 . Plant litter : decomposition , humus formation , carbon sequestration , 2nd ed .
Springer , 338 pp. , ISBN 3 - 540 - 74922 - 5 Jump up ^ Levin , L. ; Forchiassin , F. ; Ramos , A.M. ( 2002 ) . `` Copper induction of lignin - modifying
enzymes in the white - rot fungus Trametes trogii '' . Mycologia. 94 : 377 -- 383 .
</item 18>

<item 19>
Humus
, 2011 . Accessed 24 Nov 2011 . < http://www.britannica.com/EBchecked/topic/276408/humus > . Jump up ^ Chertov , O.G. ; Kornarov , A.S. ; Crocker , G. ; Grace ,
P. ; Klir , J. ; Körschens , M. ; Poulton , P.R. ; Richter , D. ( 1997 ) . `` Simulating trends of soil organic carbon in seven long - term experiments using
the SOMM model of the humus types '' . Geoderma. 81 : 121 -- 135 . doi : 10.1016 / S0016 - 7061 ( 97 ) 00085 - 2 . Jump up ^ Baritz , R. , 2003 . Humus forms in
forests of the northern German lowlands . Schweizerbart , Stuttgart , Germany , 145 pp. ( 2 ) Jump up ^ Bunting , B.T. ; Lundberg , J. ( 1995 ) .
</item 19>

<item 20>
Humus
The process that converts soil organic matter into humus feeds the population of microorganisms and other creatures in the soil , and thus maintains high and
healthy levels of soil life . The rate at which soil organic matter is converted into humus promotes ( when fast ) or limits ( when slow ) the coexistence of
plants , animals , and microorganisms in the soil . Effective humus and stable humus are additional sources of nutrients for microbes : the former provides a
readily available supply and the latter acts as a longeval storage reservoir . Decomposition of dead plant material causes complex organic compounds to be
slowly oxidized ( lignin - like humus ) or to decompose into simpler forms ( sugars and amino sugars , and aliphatic and phenolic organic acids ) , which are
further transformed into microbial biomass ( microbial humus ) or reorganized , and further oxidized , into humic assemblages ( fulvic and humic acids ) , which
bind to clay minerals and metal hydroxides . The ability of plants to absorb humic substances with their roots and metabolize them has been long debated . There
is now a consensus that humus functions hormonally rather than simply nutritionally in plant physiology .
</item 20>
=== END ITEM id=5273d60e23c49489 ===

=== ITEM id=9f2c3d727e5caa84 ===
Gold sentences and facts:
Sentence 0: William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story writer.
  Fact 0.0: William Somerset Maugham was born 25 January 1874.
  Fact 0.1: William Somerset Maugham died 16 December 1965.
  Fact 0.2: William Somerset Maugham is better known as W. Somerset Maugham.
  Fact 0.3: William Somerset Maugham was British.
  Fact 0.4: William Somerset Maugham was a playwright.
  Fact 0.5: William Somerset Maugham was a novelist.
  Fact 0.6: William Somerset Maugham was a short story writer.
  Fact 0.7: William Somerset Maugham's name includes the post-nominal CH.
Sentence 1:  He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
  Fact 1.0: W. Somerset Maugham was among the most popular writers of his era.
  Fact 1.1: W. Somerset Maugham was reputedly the highest-paid author during the 1930s.
Sentence 2: Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.
  Fact 2.0: Thomas Merton, O.C.S.O., was born January 31, 1915.
  Fact 2.1: Thomas Merton died December 10, 1968.
  Fact 2.2: Thomas Merton was an American Catholic writer.
  Fact 2.3: Thomas Merton was a theologian.
  Fact 2.4: Thomas Merton was a mystic.
Sentence 3:  In 1949, he was ordained to the priesthood and given the name Father Louis.
  Fact 3.0: In 1949, Thomas Merton was ordained to the priesthood.
  Fact 3.1: Thomas Merton was given the name Father Louis.

Retrieved items:
<item 1>
Thomas Merton Award
The Thomas Merton Award has been awarded since 1972 by the Thomas Merton Center for Peace and Social Justice in Pittsburgh, United States.

 It is named after Thomas Merton and is given annually to "national and international individuals struggling for justice."
</item 1>

<item 2>
Michael Moorcock
Michael John Moorcock (born 18 December 1939) is an English writer, primarily of science fiction and fantasy, who has also published literary novels.

 He is best known for his novels about the character Elric of Melniboné, a seminal influence on the field of fantasy in the 1960s and 1970s.
</item 2>

<item 3>
Robert Calder (writer)
Robert Lorin Calder, a Canadian writer and professor, won the Governor General's Award for English-language non-fiction in 1989 for his "Willie: The Life of W.
Somerset Maugham", a biography based on extensive archival work and interviews with surviving associates of Maugham, in particular Alan Searle.

 Unlike Ted Morgan, who had obtained permission from Maugham's executors to publish from Maugham's letters in his biography (1980), Calder was refused
permission to do so by the Royal Literary Fund and had to rely on paraphrase in referencing Maugham's unpublished correspondence.
</item 3>

<item 4>
W. Somerset Maugham
William Somerset Maugham CH ( ; 25 January 1874 – 16 December 1965), better known as W. Somerset Maugham, was a British playwright, novelist and short story
writer.

 He was among the most popular writers of his era and reputedly the highest-paid author during the 1930s.
</item 4>

<item 5>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 5>

<item 6>
International Thomas Merton Society
The International Thomas Merton Society, founded in 1987, is a learned society which studies the works of American Catholic writer and mystic Thomas Merton.

 It sponsors conferences and co-publishes a journal, "The Merton Seasonal".

 The society and the Thomas Merton Center are located at Bellarmine University in Louisville, Kentucky, U.S.A.
</item 6>

<item 7>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 7>

<item 8>
The Razor's Edge (1946 film)
The Razor's Edge is the first film version of W. Somerset Maugham's 1944 novel of the same name.

 It was released in 1946 and stars Tyrone Power, Gene Tierney, John Payne, Anne Baxter, Clifton Webb, Herbert Marshall, with a supporting cast including Lucile
Watson, Frank Latimore and Elsa Lanchester.

 Marshall plays Somerset Maugham.

 The film was directed by Edmund Goulding.
</item 8>

<item 9>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 9>

<item 10>
List of works about Thomas Merton
The following is a list of works about Thomas Merton, publications about Thomas Merton, the Trappist monk from Abbey of Gethsemani.

 The bibliography is organized into categories.

 A separate list of works by Thomas Merton is also available.
</item 10>

<item 11>
William Pynchon
William Pynchon (October 11, 1590 – October 29, 1662) was an English colonist and fur trader in North America best known as the founder of Springfield,
Massachusetts, USA.

 He was also a colonial treasurer, original patentee of the Massachusetts Bay Colony, and the iconoclastic author of the New World's first banned book.

 An original settler of Roxbury, Massachusetts, Pynchon became dissatisfied with that town's notoriously rocky soil and in 1635, led the initial settlement
expedition to Springfield, Hampden County, Massachusetts, where he found exceptionally fertile soil and a fine spot for conducting trade.

 In 1636, he returned to officially purchase its land, then known as "Agawam."

 In 1640, Springfield was officially renamed after Pynchon's home village, now a suburb of Chelmsford in Essex, England — due to Pynchon's grace following a
dispute with Hartford, Connecticut's Captain John Mason over, essentially, whether to treat local natives as friends or enemies.

 (Pynchon was a man of peace and also very business-minded — thus he advocated for friendship with the region's natives.)
</item 11>

<item 12>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 12>

<item 13>
Adam Fox
Adam Fox (1883 – 1977), Canon, was the Dean of Divinity at Magdalen College, Oxford.

 He was one of the first members of the "Inklings", a literary group which also included C.S. Lewis and J.R.R. Tolkien.

 Between 1938 and 1942 he was Professor of Poetry.

 Later he became Canon of Westminster Abbey and he is buried there in Poet's Corner.

 He was also Warden (Headmaster) of the famous Radley College.
</item 13>

<item 14>
Thomas Merton
Thomas Merton, O.C.S.O. (January 31, 1915 – December 10, 1968) was an American Catholic writer, theologian and mystic.

 A Trappist monk of the Abbey of Gethsemani, Kentucky, he was a poet, social activist, and student of comparative religion.

 In 1949, he was ordained to the priesthood and given the name Father Louis.
</item 14>

<item 15>
Godwin Birchenough
The Very Reverend Godwin Birchenough (27 October 1880, Macclesfield, Cheshire – 3 March, 1953) was the only son of Walter Edwin Birchenough and was the grandson
of John Birchenough, a prominent Macclesfield silk manufacturer.

 Godwin Birchenough, who was also a nephew of Sir Henry Birchenough, the President of the British South Africa Company, was educated at Rugby and Oriel College,
Oxford.

 Birchenough was ordained in 1905 and was Vicar of Moor Allerton between 1913 and 1921.

 He became an honorary Canon of Chelmsford Cathedral in 1933 and in 1941 became Dean of Ripon Cathedral, becoming Dean Emeritus in 1951.

 An eminent author, he was also vice chairman of the Additional Curates Society between 1934 and 1944.

 Godwin Birchenough married Edith, daughter of Ernest Keay in 1912, he died on 3 March 1953.
</item 15>

<item 16>
Charles Leslie Wrenn
Charles Leslie Wrenn (1895–1969) was a British scholar.

 He became Rawlinson and Bosworth Professor of Anglo-Saxon at the University of Oxford in 1945, the successor in the chair of J.R.R. Tolkien, and held the
position until 1963.

 Wrenn was a Fellow of Pembroke College, Oxford.

 He was also a member of the Oxford literary discussion group known as the "Inklings", which included C. S. Lewis and Tolkien.

 Some of the work published by Wrenn includes "The English Language" (1949), "A Study of Old English Literature" (1967)"," and "An Old English Grammar," written
with Randolph Quirk (1955, rev. 1957).

 His literary interests were primarily comparative literature and later poets including T. S. Elliot.
</item 16>

<item 17>
Somerset Maugham Award
The Somerset Maugham Award is a British literary prize given each May by the Society of Authors.

 It is awarded to the best writer or writers of a book published in the past year who is under the age of 35.

 The prize was instituted in 1947 by William Somerset Maugham and thus bears his name.

 The award is to be spent on foreign travel.

 The total fund for each year is £12,000.
</item 17>

<item 18>
H. G. Wood
Herbert George Wood (2 September 1879 – 9 March 1963), best known as H. G. Wood was a British theologian and academic.

 He was a lecturer in the New Testament from 1910 to 1940 at Woodbrooke College.

 At the University of Birmingham, he was the first Edward Cadbury Professor of Theology, holding the chair from 1940 to 1946, and was also Dean of the Faculty
of Arts from 1943 to 1946.
</item 18>

<item 19>
Paul Schulte
Paul Schulte OMI (1896 – 1975), was a German priest and missionary, known as the "Flying Priest", who founded MIVA ("Missionary International Vehicular
Association") to provide automobiles, boats and airplanes for the service of missions throughout the world.
</item 19>

<item 20>
Trio (film)
Trio (also known as W. Somerset Maugham's Trio) is a 1950 British anthology film based on three short stories by W. Somerset Maugham: "The Verger", "Mr.
Know-All" and "Sanatorium".

 Ken Annakin directed "The Verger" and "Mr. Know-All", while Harold French was responsible for "Sanatorium".
</item 20>
=== END ITEM id=9f2c3d727e5caa84 ===

=== ITEM id=e795c12f1671ca87 ===
Gold sentences and facts:
Sentence 0: In most of the world speed limit signs display the limitation within a red circle . This design follows the style set out by the Vienna Convention on Road Signs and Signals , with the exception of United States and Canada . All countries globally worldwide ( except the United Kingdom and United States ) use metric speed limits in kilometres per hour . Metric signs are optional in the United States though less commonly seen , while Samoa uses both units . In Ontario , Canada , the type , location , and frequency of speed limit signs is covered by regulation 615 of the Ontario Highway Traffic Act .
  Fact 0.0: In most of the world, speed limit signs display the limitation within a red circle.
  Fact 0.1: The red-circle speed limit sign design follows the style set out by the Vienna Convention on Road Signs and Signals.
  Fact 0.2: The Vienna Convention style is not followed by the United States and Canada.
  Fact 0.3: All countries worldwide, except the United Kingdom and the United States, use metric speed limits in kilometres per hour.
  Fact 0.4: Metric speed limit signs are optional in the United States.
  Fact 0.5: Metric speed limit signs are less commonly seen in the United States.
  Fact 0.6: Samoa uses both units for speed limits.
  Fact 0.7: In Ontario, Canada, the type, location, and frequency of speed limit signs is covered by regulation 615 of the Ontario Highway Traffic Act.

Retrieved items:
<item 1>
Speed limit
1992 . Retrieved 2010 - 07 - 10 . fatal accident rates on rural Interstate highways posted at 65 mph or rural non-Interstate highways posted at 55 mph had not
significantly changed after the implementation of the 65 - mph speed limit . Jump up ^ `` South Dakota Speed Monitoring '' ( PDF ) . South Dakota Department of
Transportation . 2012 . Retrieved 2014 - 12 - 19 . Jump up ^ `` Written Answers to Questions : Road Accidents '' . Hansard . House of Commons . 2003 - 01 - 31 .
Retrieved 2010 - 04 - 23 . TRL research on urban speed management methods published in 1998 ( TRL Report 363 ) found only an average 1 mph drop in speeds and no
discernible accident reduction in accidents in 20 mph limits using only signs . Advisory speed limits are not normally approved in England and Wales . However ,
the more successful 20 mph zones that use self enforcing traffic calming features achieved average speed reductions of around 10 mph which produced a 70 per
cent .
</item 1>

<item 2>
Speed limit
; for example California Vehicle Code section 22350 which states that `` No person shall drive a vehicle upon a highway at a speed greater than is reasonable
... and in no event at a speed which endangers the safety of persons or property '' . The basic speed law is almost always supplemented by specific maximum or
minimum limits , but applies regardless . The reasonable speed may be different than the posted speed limit in conditions such as fog , heavy rain , ice , snow
, gravel , sharp corners , blinding glare , darkness , crossing traffic , or when there is an obstructed view of orthogonal traffic -- such as by road curvature
, parked cars , vegetation , or snow banks -- thus limiting the Assured Clear Distance Ahead ( ACDA ) . Basic speed laws are statutized reinforcements of the
centuries - old common law negligence doctrine as specifically applied to vehicular speed .
</item 2>

<item 3>
Speed limit
189 , p. 335 , ( California Supreme Court reporter ) . July 27 , 1922 . Retrieved 2013 - 07 - 27 . This is but a reiteration of the rule , in statutory form ,
which has always been in force without regard to a statutory promulgation to the effect that drivers or operators of vehicles , and more particularly motor
vehicles , must be specially watchful in anticipation of the presence of others at places where other vehicles are constantly passing , and where men , women ,
and children are liable to be crossing , such as corners at the intersections of streets or other similar places or situations where people are likely to fail
to observe an approaching automobile . ^ Jump up to : www.destatis.de ( 10 July 2013 ) . `` Unfallentwicklung auf deutschen Straßen 2012 ( Crashes on German
Roads 2012 ) '' ( PDF ) . Statistisches Bundesamt ( Federal Statistics Office ) . Statistisches Bundesamt . Retrieved 2013 - 09 - 23 .
</item 3>

<item 4>
Speed limit
Bundesanstalt für Straßenwesen ( Federal Highway Research Institute ) . Bundesanstalt für Straßenwesen . Retrieved 2013 - 09 - 10 . Check date values in : year
= / date = mismatch ( help ) Jump up ^ Liu , Cejun ; Chen , Chou - Lin ( 2009 ) . `` An Analysis of Speeding - Related Crashes : Definitions and the Effects of
Road Environments '' ( PDF ) . National Highway Traffic Safety Administration . Jump up ^ http://www.thenewspaper.com/news/38/3801.asp Jump up ^
http://www.nbcdfw.com/investigations/Dallas-Freeways-Where-Almost-Everyone-Speeds-138851784.html Jump up ^ `` Design Speed , Operating Speed , and Posted Speed
Practices ( Report 504 ) '' ( PDF ) . National Cooperative Highway Research Program . Jump up ^ `` Design Speed , Operating Speed , and Posted Speed Practices (
Report 504 ) '' ( PDF ) . National Cooperative Highway Research Program . A significant concern with the 1954 design speed concept was the language of the
definition and its relationship with operational speed measures .
</item 4>

<item 5>
Speed limit
In the European Union , large signposts showing the national ( default ) speed limits of the respective country are usually erected immediately after border
crossings , with a repeater sign some 200 to 500 m ( 660 to 1,640 ft ) after the first sign . Some places provide an additional `` speed zone ahead '' ahead of
the restriction and speed limit reminder signs may appear at regular intervals which may be painted on the road surface . Signs are normally placed on both
sides of the road and in some places there are small ( less than 1 / 4 the size of the sign ) rectangular orange reflector flags attached to both upper right
corners of both signs . The speed limit sign marking the new speed zone may also have the orange flags ; this practice can be observed in New York on highways
where the speed limit varies such as New York State Route 17 . Speed limits on European Motorways in km / h Signage in many countries , especially in Europe ,
conforms to the Vienna Convention on Road Signs and Signals using black text with a red circle on a white background . In the United States , the signs are
usually rectangular with the words `` SPEED LIMIT '' and the values in black on a white background .
</item 5>

<item 6>
Speed limit
The speeding fatality rate for local roads is three times that for Interstates Jump up ^ http://www.pe.com/articles/speed-776756-survey-limit.html Jump up ^
http://caselaw.findlaw.com/mt-supreme-court/1110919.html Jump up ^
http://vincenzeslaw.com/4-ways-virginia-reckless-driving-charges-handled-differently-fairfax-county-arlington-alexandria-stafford/ Jump up ^ `` Traffic
Operations : Road Signs '' . Government of South Australia . 2002 - 08 - 23 ( last update date ) . Retrieved 2010 - 09 - 26 . Most regulatory signs are
rectangular with a black legend on a white background ... ( exceptions include ) speed restriction signs ( symbol enclosed in a red circle ) '' Check date
values in : date = ( help ) Jump up ^ `` Speed Zoning Information '' ( PDF ) . Institute of Transportation Engineers . 22 March 2004 . Retrieved 2009 - 09 - 17
. Jump up ^ MUTCD Sections 2B.
</item 6>

<item 7>
Speed limit
The U.S. Federal Highway Administration 's Manual on Uniform Traffic Control Devices provides guidelines for the appearance of speed limit signs . In Alaska and
California , speed limits are often labeled `` MAXIMUM SPEED '' instead . In Oregon , most speed limit signs just say `` SPEED '' and the number . Canada has
similar signs bearing the legend `` MAXIMUM '' and in km / h instead of mph . `` Maximum '' is used instead of `` Speed Limit '' because it has similar meanings
in English and French . Australian signs are rectangular but have a red circle like the Vienna Convention signs . The speed limit is commonly set at or below
the 85th percentile operating speed ( being the speed which no more than 15 % of traffic is exceeding ) and in the US is frequently set 4 to 8 mph ( 6 to 13 km
/ h ) below that speed . Thus , if the 85th percentile operating speed as measured by a Traffic and Engineering Survey exceeds the design speed , legal
protection is given to motorists traveling at such speeds ( design speed is `` based on conservative assumptions about driver , vehicle and roadway
characteristics '' ) .
</item 7>

<item 8>
Speed limit
Variable speed limits ( edit ) Example variable speed limit sign in the United States Digital speed limit sign for variable speed limits In 1965 , the first
known experiments with variable speed limit signs took place on a 30 km stretch of German motorway A8 between Munich and the border city of Salzburg , Austria .
Mechanically variable message signs could display speeds of 60 , 80 and 100 km / h , `` danger zone '' or `` accident '' . Personnel monitored traffic using
video technology , and manually controlled the signage . Beginning in the 1970s , additional advanced traffic control systems were put into service . Modern
motorway control systems can work without human intervention using various types of sensors to measure traffic flow and weather conditions . In 2009 , 1,300 km
( 810 mi ) of German motorways were equipped with such systems . In the late 1960s , heavily traveled portions of the New Jersey Turnpike began using variable
speed limit signs , in combination with variable message signs . Officials can adjust the speed limit according to weather , traffic conditions , and
construction .
</item 8>

<item 9>
Speed limit
p. 343 . External links ( edit ) Wikimedia Commons has media related to Speed limit signs and Driver speed and relative risk of an accident . Global map of
speed limits from Wikispeedia A Walk Through The History of Speed Limit Signs in The US John F. Carr 's State Traffic and Speed Laws Global map of speed limits
from OpenStreetMap Traffic signs Signs Warning sign Regulatory sign Prohibitory traffic sign Mandatory sign Special regulation sign Stop sign Yield sign
Crossbuck Dead End sign One - way traffic Speed limit ( by country ) Advisory speed limit Information sign Direction , position , or indication sign Variable -
message sign Bilingual sign Driver location signs Logo sign Priority to the right By comparison Comparison of European road signs Comparison of MUTCD -
influenced traffic signs Comparison of traffic signs in English - speaking countries By country Africa Botswana Mauritius South Africa Zimbabwe Asia Azerbaijan
Bangladesh Brunei Cambodia China Hong Kong India Indonesia Iran Israel Japan Laos Malaysia Nepal Pakistan Singapore South Korea Sri Lanka Thailand Turkey United
Arab Emirates Vietnam Europe Austria Bosnia and Herzegovina Czech Republic Denmark Estonia Finland France Germany Greece Iceland Ireland Italy Liechtenstein
Netherlands Norway Poland Sweden Switzerland Ukraine United Kingdom Scotland Wales North America Canada Mexico United States Oceania Australia New Zealand South
America Argentina Brazil Chile Colombia Lights Traffic
</item 9>

<item 10>
Speed limit
Per distance traveled , consequences of inappropriate speed are more frequent on lower speed , lower quality roads ; in the United States , for example , the ``
speeding fatality rate for local roads is three times that for Interstates '' Citations for violations of the basic speed law without a crash have sometimes
been ruled unfairly vague or arbitrary , hence a violation the due process of law , at least in the State of Montana . Even within states , differing
jurisdictions ( counties and cities ) choose to prosecute similar cases with differing approaches . Maximum speed limits ( edit ) A speed limit sign in Ontario
In France city sign has value of speed limit A street limited at 30 km / h End of speed limit , previous speed limit applies Most public roads in most countries
have a legally assigned numerical maximum speed limit which applies on all roads unless otherwise stated ; lower speed limits are often shown on a sign at the
start of the restricted section , although the presence of streetlights or the physical arrangement of the road may sometimes also be used instead . A posted
speed limit may only apply to that road or to all roads beyond the sign that defines them depending on local laws .
</item 10>

<item 11>
Speed limit
This mean that the speed limit should be adequate in regard to some factors such as , for instance , the view ahead and the view to the right . To be effective
, speed limit needs to be set up with road infrastructure , education or enforcement activity . A 1998 US Federal Highway administration report cited a number
of studies regarding the effects of reductions in speed limits and the observed changes in speeding , fatalities , injuries and property damage which followed :
Results from lowering speed limits . Country ( year of research publication ) Speed limit reduction Reported change Australia ( 1992 ) 110 km / h to 100 km / h
Injury crashes declined by 19 % Australia ( 1996 ) 5 -- 20 km / h decreases No significant change ( 4 % increase relative to sites not changed ) Denmark ( 1990
) 60 km / h to 50 km / h Fatal crashes declined by 24 % Injury crashes declined by 9 % Germany ( 1994 ) 60 km / h to 50 km / h Crashes declined by 20 % Sweden (
1990 ) 110 km / h to 90 km / h Speeds declined by 14 km / h Fatal crashes declined by 21 % Switzerland (
</item 11>

<item 12>
Speed limit
Jump up ^ MUTCD Sections 2B. 13 - 16 # 12 Jump up ^ `` California Vehicle Code § 21400 ( b ) '' . The State of California . January 1 , 2012 . Retrieved 2013 -
07 - 28 . Jump up ^ Transportation Research Board of the National Academies ; Kay Fitzpatrick ; Paul Carlson ; Marcus A. Brewer ; Mark D. Wooldridge ; Shaw -
Pin Miaou ; Texas Transportation Institute ( October 6 , 2003 ) . NCHRP Report 504 -- Design Speed , Operating Speed , and Posted Speed Practices ( PDF ) .
onlinepubs.trb.org . Washington , D.C. : National Academies Press . p. 88 . ISBN 0 - 309 - 08767 - 8 . ISSN 0077 - 5614 . Archived from the original on April 12
, 2014 . Retrieved 2009 - 09 - 16 .
</item 12>

<item 13>
Speed limit
Japan and South Korea use their normal speed limit sign , with a line below the limit . Common minimum speed limit sign The United Arab Emirates uses both
Western Arabic and Eastern Arabic numerals Argentina Canada Chile Colombia Japan Philippines South Korea United States United States ( dual maximum and minimum
speeds ) United States ( metric ) United States ( metric , dual maximum and minimum speeds ) Special speed limits ( edit ) In some countries , speed limits may
apply to certain classes of vehicles , or special conditions such as night - time . Usually these speed limits will be reduced from the normal limit for safety
reasons . Australia - Speed limit during certain times Australia - Road Train speed limit New Zealand - Limited Speed Zone ( Maximum speed limit is 100 km / h ,
reduces to 50 km / h if dangerous conditions exist such as bad weather ) Romania - Trucks speed limit United States - Roadworks zone speed limit United States -
Trucks speed limit United States - Towed vehicles speed limit United States - Night time speed limit Unique speed limit sign in the United States on evacuation
routes requiring drivers to maintain the maximum safe speed Safe speed sign in South Korea Speed limit derestriction ( edit ) In some countries , derestriction
signs are used to mark where a speed zone ends .
</item 13>

<item 14>
Speed limit
App . 2d 636 '' . Official California Appellate Reports ( 2nd Series , Vol. 22 , p. 22 ) . September 25 , 1937 . Jump up ^ `` Alarid v. Vanier , 50 Cal. 2d 617
'' . Official California Reports , 2nd Series Vol. 50 , p. 617 ( California Supreme Court reporter ) . July 17 , 1958 . See Official California Reports online
Jump up ^ `` Speeds on Rural Interstate Highways Relative to Posting the 40 mph Minimum Speed Limit '' . U.S. Bureau of Transportation Statistics ( BTS ) . 2004
. Retrieved 2010 - 09 - 29 . The relevance of posting the 40 mile per hour ( mph ) minimum speed limit on the Interstate Highway System has been increasingly
called into question since the National Highway System Designation Act of 1995 repealed the federally sanctioned maximum speed limit . In this study , data were
collected on major interstate highways in Florida to evaluate speed distribution relative to the 40 mph posted minimum speed limit .
</item 14>

<item 15>
Speed limit
Maximum speed limit ( edit ) Speed limit sign for 50 km / h ( Vienna Convention Sign C14 , most of the world follows this pattern ) UK sign for 50 mph Standard
speed limit sign used in Australia showing 50 km / h Alternative Vienna Convention sign with a yellow background used in some countries , such as Sweden ,
Finland and Iceland Ireland includes the symbol `` km / h '' since going metric in 2005 Japan uses blue numerals Samoa uses both miles per hour and kilometres
per hour The United Arab Emirates uses both Western Arabic and Eastern Arabic numerals Canada ( displayed in km / h ) Canada ( Ontario ) Canada ( Yukon and
British Columbia ) United States ( in mph ) United States ( Oregon variant ) United States ( metric ) Minimum speed limit ( edit ) Minimum speed limit signs are
usually a blue circle with a white border and the limit in white . Some South American countries ( e.g. : Argentina ) , use a red border . Japan and South Korea
use their normal speed limit sign , with a line below the limit .
</item 15>

<item 16>
Speed limit
The speed limit beyond the sign is the prevailing limit for the general area , for example the sign might be used to show the end of an urban area . In the
United Kingdom , the sign means that the national speed limit applies ( 60 mph on open roads , 70 mph on dual carriageways and motorways ) . In New Zealand it
means you are on an open road , but the maximum legal speed of 100 km / h still applies On roads without a general speed limits , such as German Autobahn , a
portion of Stuart Highway , and rural areas on the Isle of Man , it really means end of all quantitative speed limits . Common maximum speed limit derestriction
sign Common minimum speed limit derestriction sign Common advisory speed limit derestriction sign Australia Australia Belgium , United Kingdom , Republic of
Ireland pre-2005 , New Zealand , Singapore , Malaysia and Switzerland Japan In Japan , additional sign of `` ← '' or `` ここ まで '' is also derestriction sign .
But `` → '' and `` ここ から '' is `` from here '' .
</item 16>

<item 17>
Speed limit
Speed limit - wikipedia Speed limit Jump to : navigation , search This article is about road speed limits . For speed of light , see special relativity . For
road speed limits in specific countries , see Speed limits by country . For rail speed limits , see Slow zone . A typical 60 km / h speed limit sign used in
Australia A typical 50 mph speed limit sign in the United States A typical 50 mph speed limit sign in the United Kingdom and 50 km / h speed limit sign in Hong
Kong Road speed limits are used in most countries to set the maximum ( or minimum in some cases ) speed at which road vehicles may legally travel on particular
stretches of road . Speed limits may be variable and in some places speed is unlimited ( e.g. on some Autobahn sections in Germany ) . Speed limits are normally
indicated on a traffic sign . Speed limits are commonly set by the legislative bodies of nations or provincial governments and enforced by national or regional
police or judicial bodies . The first maximum speed limit was the 10 mph ( 16 km / h ) limit introduced in the United Kingdom in 1861 .
</item 17>

<item 18>
Speed limit
In international European roads , speed should be taken into account at design stage . Maximum speed recommended by international European road design standard
Road classification 60 km / h 80 km / h ( 50 mph ) 100 km / h ( 60 mph ) 120 km / h ( 75 mph ) 140 km / h ( 85 mph ) Motorway x 80 100 120 140 Express road 60
80 100 120 x Road 60 80 100 x x Minimum speed limits ( edit ) UK minimum speed limit sign Some roads also have `` minimum speed limits '' , where slow speeds
can impede traffic flow or be dangerous . Signs often use blue circles based on the obligatory signs of the Vienna Convention on Road Signs and Signals . A
Japanese minimum speed sign has the same design as a maximum speed sign , but with a horizontal line below the number . In the United States of America , they
are also identical to their respective maximum speed limit signs with the exception of the text `` MINIMUM SPEED '' . This minimum speed is not so common , as
the risk usually raise with higher speed and not with lower speed .
</item 18>

<item 19>
Speed limit
Retrieved 2009 - 09 - 16 . ^ Jump up to : http://tti.tamu.edu/documents/1465-1.pdf Jump up ^
http://azdot.gov/business/engineering-and-construction/traffic/faq/establishing-speed-limits Jump up ^
http://www.ksdot.org/bureaus/burTrafficSaf/brochures/establishingspeedlimits.asp Jump up ^ Public opposition to speed limits being set by an authority , often
arise because such agency has been viewed as abusing its power -- such as by arbitrary indiscretion or by creating `` speed traps . '' Because an expert can
theoretically calculate a safer speed limit , than the populace 's vote by driving , it is beneficial that local governments preserve strong public trust with
their integrity in speed regulation . See A Policy on Geometric Design of Highways and Streets , AASHTO , 4th Ed. , 2001 ; ISBN 1 - 56051 - 156 - 7 Jump up ^
USLIMITS2 : A Tool to Aid Practitioners in Determining Appropriate Speed Limit Recommendations Jump up ^ `` Riggs v. Gasser Motors , 22 Cal . App .
</item 19>

<item 20>
Speed limit
The 2009 technical report An Analysis of Speeding - Related Crashes : Definitions and the Effects of Road Environments by the National Highway Traffic Safety
Administration showed that about 55 percent of all speeding - related crashes in fatal crashes had `` exceeding posted speed limits '' among their crash factors
, and 45 percent had `` driving too fast for conditions '' among their crash factors . However , the authors of the report did not attempt to determine whether
the factors were actually a crash cause , contributor , or an unrelated factor . Furthermore , separate research finds that only 1.6 % of crashes are `` caused
'' by drivers that exceed the posted speed limit . Finally , exceeding the posted limit may not be a remarkable factor in crash analysis as there exist roadways
where virtually all motorists are in technical violation of the law .
</item 20>
=== END ITEM id=e795c12f1671ca87 ===

=== ITEM id=a308dcbb1d13106f ===
Gold sentences and facts:
Sentence 0: The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna (Tenerife, Canary Islands, Spain).
  Fact 0.0: The Church of the Guanche People's Spanish name is 'Iglesia del Pueblo Guanche'.
  Fact 0.1: The Church of the Guanche People is a religious organisation.
  Fact 0.2: The Church of the Guanche People was founded in 2001.
  Fact 0.3: The Church of the Guanche People was founded in the city of San Cristobal de La Laguna.
  Fact 0.4: San Cristobal de La Laguna is in Tenerife, Canary Islands, Spain.
Sentence 1:  Tenerife is the largest and most populous island of Macaronesia.
  Fact 1.0: Tenerife is the largest island of Macaronesia.
  Fact 1.1: Tenerife is the most populous island of Macaronesia.

Retrieved items:
<item 1>
Teide National Park
Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
</item 1>

<item 2>
Tenerife
Tenerife ( ; ] ) is the largest and most populated island of the seven Canary Islands.

 It is also the most populated island of Spain, with a land area of 2034.38 km2 and 898,680 inhabitants, 43 percent of the total population of the Canary
Islands.

 Tenerife is the largest and most populous island of Macaronesia.
</item 2>

<item 3>
Hermigua
Hermigua is a town and a municipality in the northeastern part of La Gomera in the province of Santa Cruz de Tenerife of the Canary Islands, Spain.

 It is located 12 km northwest of the island's capital, San Sebastián de la Gomera.

 The Garajonay National Park covers the southern part of the municipality.
</item 3>

<item 4>
Guanche mummies
Guanche mummies are the intentionally desiccated remains of members of the indigenous Guanche people of the Canary Islands.

 The majority of Guanche mummies were made during the eras prior to Spanish settlement of the area in the 15th century.

 The methods of embalming are similar to those that were used by the Ancient Egyptians, though fewer mummies remain from the Guanche due to looting and
desecration.
</item 4>

<item 5>
Chiguata District
Cherubs also decorate the circular cornice, along with four saints in full-length reliefs that occupy the "pechinas" of the columns that sustain the temple's
dome, which is considered one of the most original works of the colony and now visited by occasional tourists.
</item 5>

<item 6>
Wheeling Island
Wheeling Island is the most populated island in the Ohio River.

 It lies within the city of Wheeling in Ohio County, West Virginia, in the United States.

 The 2000 census showed a resident population of 3,142 people on the island, which has a land area of 1.514 km² (374 acres).

 Neville Island, PA is larger (3.4 km²) but has fewer people (1,232).
</item 6>

<item 7>
Cay (volcano)
Cay is a stratovolcano in the South Volcanic Zone of the Andes in Aysén del General Carlos Ibáñez del Campo Region, Chile.

 The volcano is located 15 km northeast of the larger Maca Volcano and about 230 km of the Chile Trench at the intersection of NW-SE and NE-SW faults of the
Liquiñe-Ofqui Fault Zone.

 The volcano is composed from basalt and dacite and there is no evidence of Holocene activity.

 Below 1000m, several parasitic cones lie on the southwest flank of the volcano.
</item 7>

<item 8>
Garajonay National Park
Garajonay National Park (Spanish: "Parque nacional de Garajonay" , ] ) is located in the center and north of the island of La Gomera, one of the Canary Islands
(Spain).

 It was declared a national park in 1981 and a World Heritage Site by UNESCO in 1986.

 It occupies 40 km (15 sq mi) and it extends into each of the six municipalities on the island.
</item 8>

<item 9>
West Indies Federation
The territories that would have become part of the Federation eventually became the nine contemporary sovereign states of Antigua and Barbuda, Barbados,
Dominica, Grenada, Jamaica, Saint Kitts and Nevis, Saint Lucia, Saint Vincent and the Grenadines, and Trinidad and Tobago; with Anguilla, Montserrat, the Cayman
Islands, and Turks and Caicos Islands becoming British overseas territories.

 British Guiana (Guyana) and British Honduras (Belize) held observer status within the West Indies Federation.
</item 9>

<item 10>
Maléku language
The Maléku Jaíka language, also called Guatuso, Watuso-Wétar, and Guetar, is an indigenous language of north central Costa Rica.

 It is a Chibchan language and Votic language spoken by around 300 to 750 indigenous Maléku people.

 This language is considered to be endangered according to The Endangered Languages Project.

 Corobicí is possibly a dialect.
</item 10>

<item 11>
Podenco Canario
Podenco Canario (In English: "Canary Islands Hound", "Canarian Warren Hound") is a breed of dog originally from the Canary Islands.

 The Podenco Canario is still used in the Canary Islands today in packs as a hunting dog, primarily used for rabbit hunting.

 The word "podenco" is Spanish for "hound".

 "Canario" means "Canarian" or "of the Canaries".
</item 11>

<item 12>
Vilsandi
The island of Vilsandi, Kihelkonna Parish, Saare County, Estonia is located in the Baltic Sea.

 It covers an area of some 9 square km and is the westernmost populated island in Estonia.

 The surrounding waters are shallow and rocky and many ships travelling the Baltic have perished nearby.

 The island of Vilsandi can be reached by boat, by truck having suitable clearance or on foot by wading from Saaremaa.

 Much of the island is now part of Vilsandi National Park, which grew from a bird reserve founded in 1910.

 It is a highly sensitive ecosystem due to the use of the area by many migratory birds as a breeding and nesting ground.

 Hunting is absolutely prohibited.

 This park is a popular tourist destination not only for local Estonians, but also people of Finland who are visiting Estonia in greater and greater numbers.
</item 12>

<item 13>
Tutuila
Tutuila is the largest and the main island of American Samoa in the archipelago of Samoan Islands.

 It is the third largest island in the Samoan Islands chain of the Central Pacific located roughly 4000 km northeast of Brisbane, Australia and over 1200 km
northeast of Fiji.

 It contains a large, natural harbor, Pago Pago Harbor, where Pago Pago, the capital of American Samoa is situated.

 Pago Pago International Airport is also located on Tutuila island.

 Its land expanse is about 68% of the total land area of American Samoa and with 56,000 people accounts for 95% of its population.

 The island has six terrestrial and three marine ecosystems.
</item 13>

<item 14>
Graph query row:
organization: Church of the Guanche People
church_connection: LOCATED_IN
city: San Cristóbal de La Laguna
city_connection: LOCATED_IN
island: Tenerife
area_connection: LOCATED_IN
area: Canary Islands
</item 14>

<item 15>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 15>

<item 16>
Mactan
Mactan or Maktan is a densely populated island located a few kilometres (~1 mile) from Cebu Island in the Philippines.

 The island is part of Cebu Province and it is divided into Lapu-Lapu City and the municipality of Cordova.

 The island is separated from Cebu by the Mactan Channel which is crossed by two bridges: the Marcelo Fernan Bridge and the Mactan-Mandaue Bridge.

 The island covers some 65 km2 and is home to some 470,000 people, making it the nation's most densely populated island.

 Along with Olango Island Group, the isles are administered as 1 city and a municipality covering 75.25 km2 .
</item 16>

<item 17>
Roque Cinchado
The Roque Cinchado is a rock formation, regarded as emblematic of the island of Tenerife (Canary Islands, Spain).

 It lies within the Teide National Park (a World Heritage Site) in the municipality of La Orotava, near the volcano of the same name, in the heart of the
island.

 The Roque Cinchado is one of the largest in the world by altitude, for the entire park totals more than 2000 metres.
</item 17>

<item 18>
Gran i General Consell
The Gran i General Consell (Catalan: "Great and General Council") was the supreme political, administrative, and representative organ of the Kingdom of Majorca.

 Since the Kingdom of Majorca did not have courts, the Gran i General Consell took over most of the functions they would otherwise have had, including the role
of a representative body.

 The Gran i General Consell evolved from the Catalan municipal councils, especially that of the City of Majorca (present-day Palma de Mallorca.

 The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova
Planta Decree of Majorca and Ibiza (28 November 1715).

 At the same time, all other separate Majorcan institutions were dissolved.
</item 18>

<item 19>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 19>

<item 20>
Adenocarpus viscosus
Adenocarpus viscosus is a shrubby species of flowering plant in the legume family Fabaceae, subfamily Faboideae.

 It is endemic to the Canary Islands where it is known locally as Codeso del Pico.

 It can be found above 1800 m on two of the islands, La Palma in Caldera de Tabouriente and Tenerife where it is a dominant shrub in Teide National Park and
occurs in parts of Corona Forestal Nature Park and Reserva Especial de las Palomas.
</item 20>
=== END ITEM id=a308dcbb1d13106f ===
