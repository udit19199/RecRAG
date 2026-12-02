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

=== ITEM id=04e1ee11ac875965 ===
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
Stability ( edit ) Much of the humus in most soils has persisted for more than 100 years , rather than having been decomposed into CO , and can be regarded as
stable ; this organic matter has been protected from decomposition by microbial or enzyme action because it is hidden ( occluded ) inside small aggregates of
soil particles , or tightly sorbed or complexed ) to clays . Most humus that is not protected in this way is decomposed within 10 years and can be regarded as
less stable or more labile . Stable humus contributes few plant - available nutrients in soil , but it helps maintain its physical structure . A very stable
form of humus is formed from the slow oxidation of soil carbon after the incorporation of finely powdered charcoal into the topsoil . This process is speculated
to have been important in the formation of the very fertile Amazonian terra preta do Indio . Horizons ( edit ) Humus has a characteristic black or dark brown
color and is organic due to an accumulation of organic carbon . Soil scientists use the capital letters O , A , B , C , and E to identify the master horizons ,
and lowercase letters for distinctions of these horizons .
</item 1>

<item 2>
Humus
Humus is a colloidal substance and increases the cation exchange capacity of soil , hence its ability to store nutrients by chelation . While these nutrient
cations are available to plants , they are held in the soil and prevented from being leached by rain or irrigation . Humus can hold the equivalent of 80 -- 90 %
of its weight in moisture , and therefore increases the soil 's capacity to withstand drought . The biochemical structure of humus enables it to moderate , i.e.
buffer , excessive acidic or alkaline soil conditions . During humification , microbes secrete sticky , gum - like mucilages ; these contribute to the crumby
structure ( tilth ) of the soil by adhering particles together and allowing greater aeration of the soil . Toxic substances such as heavy metals and excess
nutrients can be chelated , i.e. , bound to the organic molecules of humus , and so prevented from leaching away . The dark , usually brown or black , color of
humus helps to warm cold soils in Spring .
</item 2>

<item 3>
Humus
x . ^ Jump up to : Vreeken - Buijs , M.J. ; Hassink , J. ; Brussaard , L. ( 1998 ) . `` Relationships of soil microarthropod biomass with organic matter and
pore size distribution in soils under different land use '' . Soil Biology and Biochemistry . 30 : 97 -- 106 . doi : 10.1016 / S0038 - 0717 ( 97 ) 00064 - 3 .
Jump up ^ Eyheraguibel , B. ; Silvestrea , J. Morard ( 2008 ) . `` Effects of humic substances derived from organic waste enhancement on the growth and mineral
nutrition of maize '' . Bioresource Technology . 99 : 4206 -- 4212 . doi : 10.1016 / j. biortech. 2007.08. 082 . Jump up ^ Zandonadi , D.B. ; Santos , M.P. ;
Busato , J.G. ; Peres , L.E.P. ; Façanha , A.R. ( 2013 ) .
</item 3>

<item 4>
Humus
^ Jump up to : Szalay , A ( 1964 ) . `` Cation exchange properties of humic acids and their importance in the geochemical enrichment of UO2++ and other cations
'' . Geochimica et Cosmochimica Acta. 28 : 1605 -- 1614 . doi : 10.1016 / 0016 - 7037 ( 64 ) 90009 - 2 . ^ Jump up to : Elo , S. ; Maunuksela , L. ; Salkinoja -
Salonen , M. ; Smolander , A. ; Haahtela , K. ( 2006 ) . `` Humus bacteria of Norway spruce stands : plant growth promoting properties and birch , red fescue
and alder colonizing capacity '' . FEMS Microbiology Ecology. 31 : 143 -- 152 . doi : 10.1111 / j. 1574 - 6941.2000. tb00679. x . ^ Jump up to : Vreeken - Buijs
, M.J.
</item 4>

<item 5>
Humus
42 ( 13 ) : 4946 -- 4951 . Bibcode : 2008EnST ... 42.4946 H . doi : 10.1021 / es800072c . PMID 18678031 . External links ( edit ) Find more aboutHumusat
Wikipedia 's sister projects Definitions from Wiktionary Quotations from Wikiquote Jerzy Weber . `` Types of humus in soils '' . Agricultural University of
Wroclaw , Poland . Retrieved 2013 - 12 - 12 . Wershaw , R.L. `` Evaluation of conceptual models of natural organic matter ( humus ) from a consideration of the
chemical and biochemical processes of humification '' ( PDF ) . pubs.usgs.gov . USGS . Retrieved 14 March 2016 . IHSS . `` What are Humic Substances ? '' .
International Humic Substances Society . Retrieved 19 February 2018 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Humus&oldid=836895980 ''
Categories : Composting Soil improvers
</item 5>

<item 6>
Humus
Soil Biology and Biochemistry . 26 ( 2 ) : 183 -- 220 . doi : 10.1016 / 0038 - 0717 ( 94 ) 90161 - 9 . Jump up ^ Humintech ® Definition Of Soil Organic Matter &
Humic Acids Based Products Jump up ^ Brady , N.C. ; Weil , R.R. ( 1999 ) . The nature and properties of soils . Upper Saddle River , N.J. : Prentice Hall , Inc
. Jump up ^ Soil biology Jump up ^ Berg , B. , McClaugherty , C. , 2007 . Plant litter : decomposition , humus formation , carbon sequestration , 2nd ed .
Springer , 338 pp. , ISBN 3 - 540 - 74922 - 5 Jump up ^ Levin , L. ; Forchiassin , F. ; Ramos , A.M. ( 2002 ) . `` Copper induction of lignin - modifying
enzymes in the white - rot fungus Trametes trogii '' . Mycologia. 94 : 377 -- 383 .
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
This suggests an ambiguous boundary between humus and soil organic matter . While distinct , humus is an integral part of soil organic matter . Humification (
edit ) Microorganisms decompose a large portion of the soil organic matter into inorganic minerals that the roots of plants can absorb as nutrients . This
process is termed `` mineralization '' . In this process , nitrogen ( nitrogen cycle ) and the other nutrients ( nutrient cycle ) in the decomposed organic
matter are recycled . Depending on the conditions in which the decomposition occurs , a fraction of the organic matter does not mineralize , and instead is
transformed by a process called `` humification '' into concatenations of organic polymers . Because these organic polymers are resistant to the action of
microorganisms , they are stable , and constitute humus . This stability implies that humus integrates into the permanent structure of the soil , thereby
improving it . Humification can occur naturally in soil or artificially in the production of compost . Organic matter is humified by a combination of
saprotrophic fungi , bacteria , microbes and animals such as earthworms , nematodes , protozoa , and arthropods .
</item 8>

<item 9>
Humus
Humus has a characteristic black or dark brown color and is an accumulation of organic carbon . Besides the three major soil horizons of ( A ) surface / topsoil
, ( B ) subsoil , and ( C ) substratum , some soils have an organic horizon ( O ) on the very surface . Hard bedrock ( R ) is not in a strict sense soil . In
soil science , humus ( derived in 1790 -- 1800 from the Latin humus for earth , ground ) denominates the fraction of soil organic matter that is amorphous and
without the `` cellular cake structure characteristic of plants , micro-organisms or animals . '' Humus significantly affects the bulk density of soil and
contributes to its retention of moisture and nutrients . In agriculture , `` humus '' sometimes also is used to describe mature or natural compost extracted
from a woodland or other spontaneous source for use as a soil conditioner . It is also used to describe a topsoil horizon that contains organic matter ( humus
type , humus form , humus profile ) . Humus is the dark organic matter that forms in soil when dead plant and animal matter decays .
</item 9>

<item 10>
Humus
For more guidance , see Wikipedia : Translation . This article may be expanded with text translated from the corresponding article in Italian . ( May 2017 )
Click ( show ) for important translation instructions . View a machine - translated version of the Italian article . Google 's machine translation is a useful
starting point for translations , but translators must revise errors as necessary and confirm that the translation is accurate , rather than simply copy -
pasting machine - translated text into the English Wikipedia . Do not translate text that appears unreliable or low - quality . If possible , verify the text
with references provided in the foreign - language article . You must provide copyright attribution in the edit summary by providing an interlanguage link to
the source of your translation . A model attribution edit summary ( using German ) : Content in this edit is translated from the existing German Wikipedia
article at ( ( : de : Exact name of German article ) ) ; see its history for attribution . You should also add the template ( ( Translated it Humus ) ) to the
talk page . For more guidance , see Wikipedia : Translation . Humus has a characteristic black or dark brown color and is an accumulation of organic carbon .
</item 10>

<item 11>
Humus
See also ( edit ) Biochar Biomass Biotic material Detritus Glomalin Humic acid Immobilization ( soil science ) Mineralization ( soil science ) Mycorrhizal fungi
and soil carbon storage Organic matter Plant litter Soil horizon Soil organic matter Soil science Terra preta References ( edit ) Jump up ^ `` Humus . ''
Dictionary.com Unabridged , version 1.1 . Random House , Inc. , 23 Sep 2008 , in ( 1 ) . Jump up ^ Whitehead , D.C. ; Tinsley , J. ( 1963 ) . `` The
biochemistry of humus formation '' . Journal of the Science of Food and Agriculture . 14 ( 12 ) : 849 -- 857 . doi : 10.1002 / jsfa. 2740141201 . Retrieved 26
July 2014 . Jump up ^ `` Humus . '' Encyclopaedia Britannica . Encyclopaedia Britannica Online . Encyclopaedia Britannica Inc. , 2011 . Accessed 24 Nov 2011 .
</item 11>

<item 12>
Humus
The process that converts soil organic matter into humus feeds the population of microorganisms and other creatures in the soil , and thus maintains high and
healthy levels of soil life . The rate at which soil organic matter is converted into humus promotes ( when fast ) or limits ( when slow ) the coexistence of
plants , animals , and microorganisms in the soil . Effective humus and stable humus are additional sources of nutrients for microbes : the former provides a
readily available supply and the latter acts as a longeval storage reservoir . Decomposition of dead plant material causes complex organic compounds to be
slowly oxidized ( lignin - like humus ) or to decompose into simpler forms ( sugars and amino sugars , and aliphatic and phenolic organic acids ) , which are
further transformed into microbial biomass ( microbial humus ) or reorganized , and further oxidized , into humic assemblages ( fulvic and humic acids ) , which
bind to clay minerals and metal hydroxides . The ability of plants to absorb humic substances with their roots and metabolize them has been long debated . There
is now a consensus that humus functions hormonally rather than simply nutritionally in plant physiology .
</item 12>

<item 13>
Humus
doi : 10.1111 / j. 1365 - 2486.2012. 02665. x . Retrieved 30 August 2014 . Jump up ^ Oades , J.M. ( 1984 ) . `` Soil organic matter and structural stability :
mechanisms and implications for management '' . Plant and soil . 76 : 319 -- 337 . doi : 10.1007 / BF02205590 . Retrieved 30 August 2014 . Jump up ^ Lehmann ,
J. , Kern , D.C. , Glaser , B. , Woods , W.I. , 2004 . Amazonian Dark Earths : origin , properties , management . Springer , 523 pp. ISBN 978 - 1 - 4020 - 1839
- 8 Jump up ^ Hargitai , L ( 1993 ) . `` The soil of organic matter content and humus quality in the maintenance of soil fertility and in environmental
protection '' . Landscape and Urban Planning . 27 ( 2 -- 4 ) : 161 -- 167 .
</item 13>

<item 14>
Humus
Humus - Wikipedia Humus Jump to : navigation , search This article is about the organic matter in soil . For the food , see Hummus . For the band , see Humus (
band ) . This article may be expanded with text translated from the corresponding article in German . ( May 2016 ) Click ( show ) for important translation
instructions . View a machine - translated version of the German article . Google 's machine translation is a useful starting point for translations , but
translators must revise errors as necessary and confirm that the translation is accurate , rather than simply copy - pasting machine - translated text into the
English Wikipedia . Do not translate text that appears unreliable or low - quality . If possible , verify the text with references provided in the foreign -
language article . You must provide copyright attribution in the edit summary by providing an interlanguage link to the source of your translation . A model
attribution edit summary ( using German ) : Content in this edit is translated from the existing German Wikipedia article at ( ( : de : Exact name of German
article ) ) ; see its history for attribution . You should also add the template ( ( Translated de Humus ) ) to the talk page .
</item 14>

<item 15>
Humus
Organic Geochemistry. 23 : 1023 -- 1028 . doi : 10.1016 / 0146 - 6380 ( 95 ) 00094 - 1 . Jump up ^ Muscoloa , A. ; Bovalob , F. ; Gionfriddob , F. ; Nardi , S.
( 1999 ) . `` Earthworm humic matter produces auxin - like effects on Daucus carota cell growth and nitrate metabolism '' . Soil Biology and Biochemistry . 31 :
1303 -- 1311 . doi : 10.1016 / S0038 - 0717 ( 99 ) 00049 - 8 . Jump up ^ Vermiculture Jump up ^ Dungait , J.A. ; Hopkins , D.W. ; Gregory , A.S. ; Whitmore ,
A.P. ( 2012 ) . `` Soil organic matter turnover is governed by accessibility not recalcitrance '' ( PDF ) . Global Change Biology . 18 ( 6 ) : 1781 -- 1796 .
doi : 10.1111 / j.
</item 15>

<item 16>
Humus
; Lundberg , J. ( 1995 ) . `` The humus profile - concept , class and reality '' . Geoderma. 40 : 17 -- 36 . doi : 10.1016 / 0016 - 7061 ( 87 ) 90011 - 5 . Jump
up ^ Di Giovanni1 , C. ; Disnar , J.R. ; Bichet , V. ; Campy , M. ( 1998 ) . `` Sur la présence de matières organiques mésocénozoïques dans des humus actuels (
bassin de Chaillexon , Doubs , France ) '' . Comptes Rendus de l'Académie des Sciences , Série IIA. 326 : 553 -- 559 . doi : 10.1016 / S1251 - 8050 ( 98 ) 80206
- 1 . Jump up ^ Nicolas Bernier and Jean - François Ponge ( 1994 ) . `` Humus form dynamics during the sylvogenetic cycle in a mountain spruce forest '' ( PDF )
.
</item 16>

<item 17>
Humus
Humus has many nutrients that improve the health of soil , nitrogen being the most important . The ratio of carbon to nitrogen ( C : N ) of humus is 10 : 1 .
Contents ( hide ) 1 Description 2 Humification 3 Stability 4 Horizons 5 Benefits of soil organic matter and humus 6 See also 7 References 8 External links
Description ( edit ) It is difficult to define humus precisely because it is a very complex substance which is not fully understood . Humus is different from
decomposing soil organic matter . The latter looks rough and has visible remains of the original plant or animal matter . Fully humified humus , on the contrary
, has a uniformly dark , spongy , and jelly - like appearance , and is amorphous ; it may gradually decompose over several years or persist for millennia . It
has no determinate shape , structure , or quality . However , when examined under a microscope , humus may reveal tiny plant , animal , or microbial remains
that have been mechanically , but not chemically , degraded . This suggests an ambiguous boundary between humus and soil organic matter .
</item 17>

<item 18>
Humus
Plant remains , including those that animals digested and excreted , contain organic compounds : sugars , starches , proteins , carbohydrates , lignins , waxes
, resins , and organic acids . Decay in the soil begins with the decomposition of sugars and starches from carbohydrates , which decompose easily as
detritivores initially invade the dead plant organs , while the remaining cellulose and lignin decompose more slowly . Simple proteins , organic acids ,
starches , and sugars decompose rapidly , while crude proteins , fats , waxes , and resins remain relatively unchanged for longer periods of time . Lignin ,
which is quickly transformed by white - rot fungi , is one of the primary precursors of humus , together with by - products of microbial and animal activity .
The humus produced by humification is thus a mixture of compounds and complex biological chemicals of plant , animal , or microbial origin that has many
functions and benefits in soil . Some judge earthworm humus ( vermicompost ) to be the optimal organic manure .
</item 18>

<item 19>
Humus
Most soils have three major horizons : the surface horizon ( A ) , the subsoil ( B ) , and the substratum ( C ) . Some soils have an organic horizon ( O ) on
the surface , but this horizon can also be buried . The master horizon ( E ) is used for subsurface horizons that have significantly lost minerals ( eluviation
) . Bedrock , which is not soil , uses the letter R . Benefits of soil organic matter and humus ( edit ) The importance of chemically stable humus is thought by
some to be the fertility it provides to soils in both a physical and chemical sense , though some agricultural experts put a greater focus on other features of
it , such as its ability to suppress disease . It helps the soil retain moisture by increasing microporosity , and encourages the formation of good soil
structure . The incorporation of oxygen into large organic molecular assemblages generates many active , negatively charged sites that bind to positively
charged ions ( cations ) of plant nutrients , making them more available to the plant by way of ion exchange . Humus allows soil organisms to feed and reproduce
, and is often described as the `` life - force '' of the soil .
</item 19>

<item 20>
Humus
, 2011 . Accessed 24 Nov 2011 . < http://www.britannica.com/EBchecked/topic/276408/humus > . Jump up ^ Chertov , O.G. ; Kornarov , A.S. ; Crocker , G. ; Grace ,
P. ; Klir , J. ; Körschens , M. ; Poulton , P.R. ; Richter , D. ( 1997 ) . `` Simulating trends of soil organic carbon in seven long - term experiments using
the SOMM model of the humus types '' . Geoderma. 81 : 121 -- 135 . doi : 10.1016 / S0016 - 7061 ( 97 ) 00085 - 2 . Jump up ^ Baritz , R. , 2003 . Humus forms in
forests of the northern German lowlands . Schweizerbart , Stuttgart , Germany , 145 pp. ( 2 ) Jump up ^ Bunting , B.T. ; Lundberg , J. ( 1995 ) .
</item 20>
=== END ITEM id=04e1ee11ac875965 ===

=== ITEM id=62316adeefe20022 ===
Gold sentences and facts:
Sentence 0: Central London Property Trust Ltd v High Trees House Ltd ( 1947 ) KB 130 ( or the High Trees case ) is an English contract law decision in the High Court . It reaffirmed and extended the doctrine of promissory estoppel in contract law in England and Wales . However , the most significant part of the judgment is obiter dicta as it relates to hypothetical facts ; that is , the landlord did not seek repayment of the full wartime rent .
  Fact 0.0: Central London Property Trust Ltd v High Trees House Ltd is cited as (1947) KB 130.
  Fact 0.1: Central London Property Trust Ltd v High Trees House Ltd is also called the High Trees case.
  Fact 0.2: Central London Property Trust Ltd v High Trees House Ltd is an English contract law decision in the High Court.
  Fact 0.3: The decision reaffirmed the doctrine of promissory estoppel in contract law in England and Wales.
  Fact 0.4: The decision extended the doctrine of promissory estoppel in contract law in England and Wales.
  Fact 0.5: The most significant part of the judgment is obiter dicta.
  Fact 0.6: The obiter dicta relates to hypothetical facts.
  Fact 0.7: In the hypothetical facts, the landlord did not seek repayment of the full wartime rent.

Retrieved items:
<item 1>
Central London Property Trust Ltd v High Trees House Ltd
Central London Property Trust Ltd v. High Trees House Ltd - wikipedia Central London Property Trust Ltd v. High Trees House Ltd Jump to : navigation , search
High Trees case Court King 's Bench Division Decided 18 July 1946 Citation ( s ) ( 1947 ) KB 130 ; ( 1956 ) 1 All ER 256 ; 62 TLR 557 ; ( 1947 ) LJR 77 ; 175 LT
333 Court membership Judge ( s ) sitting Denning J Keywords Promissory estoppel Central London Property Trust Ltd v High Trees House Ltd ( 1947 ) KB 130 ( or
the High Trees case ) is an English contract law decision in the High Court . It reaffirmed and extended the doctrine of promissory estoppel in contract law in
England and Wales . However , the most significant part of the judgment is obiter dicta as it relates to hypothetical facts ; that is , the landlord did not
seek repayment of the full wartime rent .
</item 1>

<item 2>
Central London Property Trust Ltd v High Trees House Ltd
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Central_London_Property_Trust_Ltd_v_High_Trees_House_Ltd&oldid=837737647 '' Categories : English
contract case law Lord Denning cases English enforceability case law English estoppel case law 1946 in British law High Court of Justice cases 1946 in case law
Hidden categories : Use British English from August 2015 Use dmy dates from February 2012 Talk Contents About Wikipedia Add links This page was last edited on
22 April 2018 , at 18 : 40 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site ,
you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About
Wikipedia
</item 2>

<item 3>
Central London Property Trust Ltd v High Trees House Ltd
It was a representation , in effect , as to the future , namely , that payment of the rent would not be enforced at the full rate but only at the reduced rate .
Such a representation would not give rise to an estoppel , because , as was said in Jorden v. Money ( 1854 ) 5 H.L.C. 185 , a representation as to the future
must be embodied as a contract or be nothing . But what is the position in view of developments in the law in recent years ? The law has not been standing still
since Jorden v. Money ( 1854 ) 5 H.L.C. 185 . There has been a series of decisions over the last fifty years which , although they are said to be cases of
estoppel are not really such . They are cases in which a promise was made which was intended to create legal relations and which , to the knowledge of the
person making the promise , was going to be acted on by the person to whom it was made and which was in fact so acted on . In such cases the courts have said
that the promise must be honoured .
</item 3>

<item 4>
Central London Property Trust Ltd v High Trees House Ltd
for last two quarters of 1945 ) . Judgment ( edit ) Based on previous judgments as Hughes v Metropolitan Railway Co , Denning J held that the full rent was
payable from the time that the flats became fully occupied in mid-1945 . However , he continued in an obiter statement that if Central London had tried to claim
for the full rent from 1940 onwards , they would not have been able to . This was reasoned on the basis that if a party leads another party to believe that he
will not enforce his strict legal rights , then the Courts will prevent him from doing so at a later stage . Being obiter dicta and in a court of first instance
this was doubly not a binding precedent , yet it essentially created the doctrine of promissory estoppel .
</item 4>

<item 5>
Central London Property Trust Ltd v High Trees House Ltd
If I were to consider this matter without regard to recent developments in the law , there is no doubt that had the plaintiffs claimed it , they would have been
entitled to recover ground rent at the rate of £ 2,500 a year from the beginning of the term , since the lease under which it was payable was a lease under seal
which , according to the old common law , could not be varied by an agreement by parol ( whether in writing or not ) , but only by deed . Equity , however
stepped in , and said that if there has been a variation of a deed by a simple contract ( which in the case of a lease required to be in writing would have to
be evidenced by writing ) , the courts may give effect to it as is shown in Berry v. Berry ( 1929 ) 2 K.B. 316 . That equitable doctrine , however , could
hardly apply in the present case because the variation here might be said to have been made without consideration . With regard to estoppel , the representation
made in relation to reducing the rent was not a representation of an existing fact .
</item 5>

<item 6>
Central London Property Trust Ltd v High Trees House Ltd
In Amalgamated Investment Co v Texas Bank it was decided that proprietory estoppel can act as a sword and not merely as a shield ( that is , it can be used as a
cause of action rather than merely providing a defence to an action ) . See also ( edit ) English contract law Estoppel Promise References ( edit ) Jump up ^
Collier v P & MJ Wright ( Holdings ) Ltd ( 2007 ) EWCA Civ 1329 Jump up ^ Amalgamated Investment Co v Texas Bank , ( 1982 ) EWHC 84 ( QB ) .
</item 6>

<item 7>
Central London Property Trust Ltd v High Trees House Ltd
Here it was binding as covering the period down to the early part of 1945 , and as from that time full rent is payable . I therefore give judgment for the
plaintiff company for the amount claimed . Significance ( edit ) Advances have been made in promissory estoppel since its inception in High Trees to create a
new inroad into the rule in Pinnel 's case that an agreement to accept part payment of a debt in full satisfaction of it is unenforceable for want of
consideration . Denning commented that such an agreement should now be enforceable under the doctrine of promissory estoppel , and indeed the plaintiff did not
seek the full debt on the basis of what was fair and , perhaps , thought was the law . However , the courts were at first reluctant to overrule or distinguish
cases like Pinnel 's case and Foakes v Beer having formed part of the common law for so long . Lady Justice Arden in Collier v P & MJ Wright ( Holdings ) Ltd (
2007 ) accepted in principle that High Trees could be used to extinguish a creditor 's right to full payment of a debt in such circumstances .
</item 7>

<item 8>
Central London Property Trust Ltd v High Trees House Ltd
Denning J held estoppel to be applicable if ... ... a promise was made which was intended to create legal relations and which , to the knowledge of the person
making the promise , was going to be acted on by the person to whom it was made and which was in fact so acted on . Contents ( hide ) 1 Facts 2 Judgment 3
Significance 4 See also 5 References Facts ( edit ) In 1937 , High Trees House Ltd leased a block of flats in Clapham , London , for a rate £ 2500 / year from
Central London Property Trust Ltd . Due to the conditions during the beginning of World War II occupancy rates were drastically lower than normal . In January
1940 , to ameliorate the situation , the parties made an agreement in writing to reduce rent by half . However , neither party stipulated the period for which
this reduced rental was to apply . Over the next five years , High Trees paid the reduced rate while the flats began to fill , and by 1945 , the flats were back
at full occupancy . Central London sued for payment of the full rental costs from June 1945 onwards ( i.e.
</item 8>

<item 9>
Central London Property Trust Ltd v High Trees House Ltd
I am satisfied that a promise such as that to which I have referred is binding and the only question remaining for my consideration is the scope of the promise
in the present case . I am satisfied on all the evidence that the promise here was that the ground rent should be reduced to £ 1,250 a year as a temporary
expedient while the block of flats was not fully , or substantially fully let , owing to the conditions prevailing . That means that the reduction in the rent
applied throughout the years down to the end of 1944 , but early in 1945 it is plain that the flats were fully let , and , indeed the rents received from them (
many of them not being affected by the Rent Restrictions Acts ) , were increased beyond the figure at which it was originally contemplated that they would be
let . At all events the rent from them must have been very considerable . I find that the conditions prevailing at the time when the reduction in rent was made
, had completely passed away by the early months of 1945 .
</item 9>

<item 10>
Central London Property Trust Ltd v High Trees House Ltd
I am satisfied that the promise was understood by all parties only to apply under the conditions prevailing at the time when it was made , namely , when the
flats were only partially let , and that it did not extend any further than that . When the flats became fully let , early in 1945 , the reduction ceased to
apply . In those circumstances , under the law as I hold it , it seems to me that rent is payable at the full rate for the quarters ending September 29 and
December 25 , 1945 . If the case had been one of estoppel , it might be said that in any event the estoppel would cease when the conditions to which the
representation applied came to an end , or it also might be said that it would only come to an end on notice . In either case it is only a way of ascertaining
what is the scope of the representation . I prefer to apply the principle that a promise intended to be binding , intended to be acted on and in fact acted on ,
is binding so far as its terms properly apply .
</item 10>
=== END ITEM id=62316adeefe20022 ===

=== ITEM id=abbeca573658155a ===
Gold sentences and facts:
Sentence 0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who successfully worked as the film director, the screenwriter, the art director and the animator.
  Fact 0.0: Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич) was born on 4 September 1924.
  Fact 0.1: Vladimir Petrovich Danilevich died on 9 October 2001.
  Fact 0.2: Vladimir Petrovich Danilevich was a well-known Soviet animator.
  Fact 0.3: Vladimir Petrovich Danilevich was a well-known Russian animator.
  Fact 0.4: Vladimir Petrovich Danilevich successfully worked as a film director.
  Fact 0.5: Vladimir Petrovich Danilevich successfully worked as a screenwriter.
  Fact 0.6: Vladimir Petrovich Danilevich successfully worked as an art director.
  Fact 0.7: Vladimir Petrovich Danilevich successfully worked as an animator.
Sentence 1: Wolfgang Becker (born 22 June 1954) is a German film director and writer.
  Fact 1.0: Wolfgang Becker was born on 22 June 1954.
  Fact 1.1: Wolfgang Becker is a German film director.
  Fact 1.2: Wolfgang Becker is a German writer.
Sentence 2:  He is best known to the international audience for his work "Good Bye Lenin!
  Fact 2.0: Wolfgang Becker is best known to the international audience for his work "Good Bye Lenin!".
Sentence 3: " (2003).
  Fact 3.0: "Good Bye Lenin!" is from 2003.

Retrieved items:
<item 1>
Good Bye, Lenin!
Good Bye, Lenin!

 is a 2003 German tragicomedy film, directed by Wolfgang Becker.

 The cast includes Daniel Brühl, Katrin Saß, Chulpan Khamatova, and Maria Simon.

 Most scenes were shot at the Karl-Marx-Allee in Berlin and around Plattenbauten near Alexanderplatz.
</item 1>

<item 2>
The Farewell Party
The Farewell Party (Hebrew: מיתה טובה‎ ‎ Mita Tova) is a 2014 Israeli drama film about the use of a euthanasia device, directed by Tal Granit and Sharon Maymon.

 It was nominated for the Ophir Award for Best Film.

 The film was screened in the Venice Days section of the 71st Venice International Film Festival and has been selected to be screened in the Contemporary World
Cinema section at the 2014 Toronto International Film Festival.

 The film was also screened in the 44th edition of the International Film Festival Rotterdam, reaching the second place in the IFFR audience award.
</item 2>

<item 3>
Aleksandr Ivanovsky
Aleksandr Ivanovsky (1881–1968) was a Russian screenwriter and film director who worked during the Soviet era.

 Ivanovsky was awarded the Stalin Prize in 1941, for his work on the 1940 film "Musical Story".

 His 1944 operetta film "Silva" was one of the most popular releases in the Soviet Union that year.
</item 3>

<item 4>
Good Bye Lenin! (soundtrack)
Good Bye Lenin!

 is the original soundtrack album of the film of the same title starring Daniel Brühl and Katrin Sass.
</item 4>

<item 5>
Viennese Girls
Viennese Girls (German:Wiener Mädeln) is a 1945 historical musical film directed by Willi Forst and starring Forst, Anton Edthofer and Judith Holzmeister.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It was the third film in Forst's "Viennese Trilogy" which also included "Operetta" (1940) and "Vienna Blood" (1942).

 The film was finished in 1945, during the closing days of the Second World War.

 This led to severe delays in its release, which eventually took place in 1949 in two separate versions.

 One was released by the Soviet-backed Sovexport in the Eastern Bloc and the other by Forst.
</item 5>

<item 6>
Stefan Ruzowitzky
Stefan Ruzowitzky (born 25 December 1961) is an Austrian film director and screenwriter.
</item 6>

<item 7>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 7>

<item 8>
Welcome, or No Trespassing
Welcome, or No Trespassing (Russian: Добро пожаловать, или Посторонним вход воспрещён , "Dobro pozhalovat, ili Postoronnim vkhod vospreshchyon " ) is a Soviet
movie by Elem Klimov made in 1964.

 It is a satirical comedy about the excessive restrictions that children face during their vacation in a Young Pioneer camp, imposed by their masters.

 Most of the actors are children, while the protagonist is the director Dynin, played by Yevgeniy Yevstigneyev.

 The film was selected to be screened in the Cannes Classics section of the 2015 Cannes Film Festival.
</item 8>

<item 9>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 9>

<item 10>
Farewell (1983 film)
Farewell (Russian: Прощание ) is a 1983 Soviet drama film based on Valentin Rasputin's novel "Farewell to Matyora" and directed by Elem Klimov.
</item 10>

<item 11>
Austrian director-screenwriter Stefan Ruzowitzky made *The Inheritors* (1998), Austria’s unsuccessful Oscar submission, and *The Counterfeiters* (2007), a WWII
drama about Nazi forgery at Sachsenhausen that won the foreign-language-film Oscar; Devid Striesow played Bernhard Krüger. German director Wolfgang Becker is
known for *Good Bye, Lenin!* (2003), starring Daniel Brühl and Katrin Saß. Other entries
</item 11>

<item 12>
Elem Klimov
Elem Germanovich Klimov (Russian: Эле́м Ге́рманович Кли́мов ; 9 July 1933 – 26 October 2003) was a Soviet Russian film director.

 He studied at VGIK, and was married to film director Larisa Shepitko.

 Klimov is best known in the West for his final film, 1985's "Come and See" ("Иди и смотри"), which follows a teenage boy in German-occupied Belarus during the
German-Soviet War and is often considered one of the greatest war films ever made.

 He also directed dark comedies, children's movies, and historical pictures.
</item 12>

<item 13>
A Student's Song of Heidelberg
A Student's Song of Heidelberg (German:Ein Burschenlied aus Heidelberg) is a 1930 German musical film directed by Karl Hartl and starring Hans Brausewetter,
Betty Bird and Willi Forst.

 It marked Hartl's directoral debut.

 The film is in the tradition of the nostalgic Old Heidelberg.
</item 13>

<item 14>
Wolfgang Becker
Wolfgang Becker (born 22 June 1954) is a German film director and writer.

 He is best known to the international audience for his work "Good Bye Lenin!

" (2003).
</item 14>

<item 15>
Devid Striesow
Devid Striesow (born 1 October 1973 in Bergen auf Rügen) is a German actor.

 He starred as "Sturmbannführer Herzog" (Bernhard Krüger) in Stefan Ruzowitzky's 2007 film "The Counterfeiters", which was awarded the Academy Award for Best
Foreign Language Film for that year.
</item 15>

<item 16>
Operetta (film)
Operetta (German: Operette) is a 1940 musical film directed by Willi Forst and starring Forst, Maria Holst and Dora Komar.

 The film was made by Wien-Film, a Vienna-based company set up after Austria had been incorporated into Greater Germany following the 1938 Anschluss.

 It is the first film in director Willi Forst's "Viennese Trilogy" followed by "Vienna Blood" (1942) and "Viennese Girls" (1945).

 The film portrays the life of Franz Jauner (1832–1900), a leading musical figure in the city.

 It is both an operetta film and a Wiener Film.
</item 16>

<item 17>
The Newcomer in The Cabbage
The Newcomer in The Cabbage (Russian: Пришелец в капусте ) is a 1989 short Soviet Russian stop-motion animation film by Vladimir Danilevich.

 It is the first film of a tetralogy about the adventures of The Newcomer Vaniusha and his friends.

 It was followed by "Vaniusha The Newcomer", "Vaniusha and The Space Pirate" and "Vaniusha and The Giant".
</item 17>

<item 18>
Vladimir Danilevich
Vladimir Petrovich Danilevich (Russian: Владимир Петрович Данилевич ; 4 September 1924 — 9 October 2001) was well-known Soviet and Russian Animator: who
successfully worked as the film director, the screenwriter, the art director and the animator.
</item 18>

<item 19>
Stefan Walz
Stefan Walz (born 1963) is a Swiss actor.

 His best known role is as Sigmund Jähn in the film "Good Bye, Lenin!

".
</item 19>

<item 20>
The entries survey European films and music drama, 1913–1961. Swedish director Mauritz Stiller’s works include *The Blizzard* (a student saves his family
estate), *Erotikon* (a professor’s wife attracts suitors), and *The Saga of Gösta Berling*, Greta Garbo’s breakout film. Hungarian director Béla Gaál made
comedies including *The Dream Car*. Other highlights: *Triumph of the Will*, Riefenstahl’s
</item 20>
=== END ITEM id=abbeca573658155a ===

=== ITEM id=8ccffe0532d46a33 ===
Gold sentences and facts:
Sentence 0: The song relates to both the Old and New Testaments . The verses reflect the Israelites ' escape out of Egypt as found in Exodus 14 . The chorus refers to healing : see John 5 : 4 , `` For an angel went down at a certain season into the pool , and troubled the water : whosoever then first after the troubling of the water stepped in was made whole of whatsoever disease he had . ''
  Fact 0.0: The song relates to both the Old Testament and the New Testament.
  Fact 0.1: The verses of the song reflect the Israelites' escape out of Egypt as found in Exodus 14.
  Fact 0.2: The chorus of the song refers to healing.
  Fact 0.3: The chorus refers to John 5:4.
  Fact 0.4: John 5:4 says an angel went down at a certain season into the pool and troubled the water.
  Fact 0.5: John 5:4 says whoever first stepped into the pool after the water was troubled was made whole of whatever disease he had.

Retrieved items:
<item 1>
Wade in the Water
Many Internet sources and popular books claim that songs such as `` Wade in the Water '' contained explicit instructions to fugitive slaves on how to avoid
capture and the route to take to successfully make their way to freedom . An example of this is cited in the book Pathways to Freedom : Maryland & the
Underground Railroad . The book explains how Harriet Tubman used the song `` Wade in the Water '' to tell escaping slaves to get off the trail and into the
water to make sure that the dogs employed by slavers lost their trail . In popular culture ( edit ) One version of the song performed by The Staple Singers
became a part of the civil rights movement in the US . `` Wade in the Water '' was a popular instrumental hit in 1966 for the Ramsey Lewis Trio , which prompted
further instrumental recordings by Herb Alpert and the Tijuana Brass , and Billy Preston ( both 1967 ) . The melody was used for the 1988 Tony ! Toni ! Toné !
hit `` Little Walter '' .
</item 1>

<item 2>
“Wade in the Water” is an English-language African American spiritual, first published by John Wesley Work II and Frederick J. Work in 1901. Its verses evoke
the Israelites’ escape from Egypt; its refrain references healing waters in John 5. It is associated with the Underground Railroad, though claims that it
encoded escape instructions are often repeated without firm evidence. The first commercial recording appeared in 1925. The Staple Singers’ version became linked
to the civil rights movement,
</item 2>

<item 3>
Wade in the Water
: Anchor Books . p. 126 . ISBN 0307790568 . External links ( edit ) Lyrics at Negrospirituals.org MIDI at Gospelsonglyrics.org Lyrics of this song at
MetroLyrics Retrieved from `` https://en.wikipedia.org/w/index.php?title=Wade_in_the_Water&oldid=833167717 '' Categories : American folk songs Bob Dylan songs
African - American spiritual songs Eva Cassidy songs 1966 singles 1967 singles Year of song unknown Songs based on American history Hidden categories : Articles
needing additional references from September 2016 All articles needing additional references All articles with specifically marked weasel - worded phrases
Articles with specifically marked weasel - worded phrases from November 2015 Articles needing additional references from February 2017 Talk Contents About
Wikipedia Deutsch Italiano Edit links This page was last edited on 30 March 2018 , at 01 : 17 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
The text lists songs associated with *Wicked*, including “Dancing Through Life,” “Popular,” “Defying Gravity,” “No Good Deed,” and “For Good.” It also includes
the labels “Tin Woodman,” VIAF identifier 314909573, LCCN no2015027498, and a Wikipedia link.
</item 4>

<item 5>
The excerpts trace several songs and works: golf’s “fore” may come from “fore-caddie,” while Colonel Bogey’s whistle inspired a march; “Wade in the Water” is a
1901-published spiritual with disputed Underground Railroad meanings; and hymns by Spafford and Scriven express faith and comfort. They also note Mozart’s
Symphony No. 40 and Barrett Browning’s love sonnets. Most material concerns “God Save the King/Queen”: its uncertain
</item 5>

<item 6>
Wade in the Water
The story follows the lives of three characters before , during , and after the great Johnstown Flood of 1889 . Selective list of recordings ( edit ) This
section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed
. ( February 2017 ) ( Learn how and when to remove this template message ) The first commercially recorded version of the song was released by Paramount Records
( sung by Sunset Four Jubilee Singers in 1925 ) , as `` Good News Chariot 's Coming and Wade in the Water '' .
</item 6>

<item 7>
Closing Time (album)
The songs on Closing Time are often noted for their lyrical content and vary in form . `` Ol ' ' 55 '' narrates the story of a man riding `` lickety splitly ''
in a car and is often seen as a song about escapism , `` like his near - contemporary Bruce Springsteen . '' This theme is also present in `` Old Shoes '' which
narrates another story about `` a footloose young stud hitting the road and semi-sneering '' , particularly in lyrics such as `` your tears can not bind me
anymore '' and `` my heart was not born to be tamed . '' Other lyrics on the album are described as melancholic , particularly `` Lonely '' , `` I Hope That I
Do n't Fall in Love with You '' and `` Grapefruit Moon '' , which are `` both self - conscious and lacklustre . '' The intro to `` Midnight Lullaby '' borrows
lyrics from the English nursery rhyme `` Sing a Song of Sixpence '' . This form of song - writing became a lifelong habit of Waits following the writing of ``
Midnight Lullaby '' , in which he `` assembled lyrics from fragments of oral tradition . ''
</item 7>

<item 8>
Wade in the Water
1925 Record label Paramount Records Artist Sunset Four Jubilee Singers Genre Negro spiritual `` Wade in the Water '' ( Roud 5439 ) is the name of a Negro
spiritual first published in New Jubilee Songs as Sung by the Fisk Jubilee Singers ( 1901 ) by John Wesley Work II and his brother , Frederick J. Work ( see
Fisk Jubilee Singers ) . It is associated with the songs of the Underground Railroad . Wade in the water Wade in the water , children Wade in the water God 's
gon na trouble the water Contents ( hide ) 1 Meaning 2 In popular culture 3 Selective list of recordings 4 References 4.1 Sources 5 External links Meaning (
edit ) The song relates to both the Old and New Testaments . The verses reflect the Israelites ' escape out of Egypt as found in Exodus 14 . The chorus refers
to healing : see John 5 : 4 , `` For an angel went down at a certain season into the pool , and troubled the water : whosoever then first after the troubling of
the water stepped in was made whole of whatsoever disease he had . ''
</item 8>

<item 9>
Wade in the Water
Peace and Happiness ( 1969 ) CCS ( 1970 ) Alex Harvey , with Rock Workshop ( 1971 ) Peter Herbolzheimer with Rhythm Combination & Brass ( 1972 ) Ellen McIlwain
Honkey Tonk Angel ( Polydor , 1972 ) Fine Young Cannibals , B - side to Blue ( 1985 ) Tony ! Toni ! Toné ! 's song `` Little Walter '' ( Who ? , 1988 ) includes
the chorus of `` Wade in the Water '' with the altered lyrics `` Hey , Little Walter ... Hey , Little Walter , listen ... Hey , Little Walter ... Somethin 's
gon na getcha , Little Walter '' Eva Cassidy ( 1997 ) Make - up Wade in the Water 7 '' ( 1997 ) Chanticleer , recorded in `` Reflections ( An Anniversary
Celebration ) '' ( 1997 ) and `` A Portrait '' ( 2005 ) Mary Mary Thankful ( 2000 ) Moses Hogan Moses Hogan Singers : Choral Series ( 2002 ) Marc Broussard 's
song `` Home '' ( Carenco ,
</item 9>

<item 10>
Wade in the Water
Toni ! Toné ! hit `` Little Walter '' . The version by Golden Gate Quartet also appears on the compilation album Nick Cave - Roots & Collaborations ( 2009 ) ,
establishing the song as one of the musical sources that have inspired the Australian artist . The band Half Man Half Biscuit parody the song in `` Took Problem
Chimp To Ideal Home Show '' on their 2008 album CSI : Ambleside , with the chorus `` wade in the watertube '' . Wade in the Water , Children is a 2008 American
documentary film directed and produced by Elizabeth Wood and Gabriel Nussbaum . It was filmed by a group of 8th grade students at the first school to reopen in
New Orleans in the aftermath of Hurricane Katrina . The film offers a shockingly intimate look into life as a child in the ruined city . The film was praised as
`` scalding stuff '' by Newsday , and won the audience award at the New Orleans International Human Rights Film Festival . Wade in the Water is the title of a
historical fiction novel by American author Michael Stephan Oates .
</item 10>

<item 11>
A Whiter Shade of Pale
Other observers have also commented that the lyrics concern a sexual relationship . Contrary to the above interpretations , Reid was quoted in the February 2008
issue of Uncut magazine as saying : I was trying to conjure a mood as much as tell a straightforward , girl - leaves - boy story . With the ceiling flying away
and room humming harder , I wanted to paint an image of a scene . I was n't trying to be mysterious with those images , I was trying to be evocative . I suppose
it seems like a decadent scene I 'm describing . But I was too young to have experienced any decadence , then . I might have been smoking when I conceived it ,
but not when I wrote . It was influenced by books , not drugs . Structurally and thematically , the song is unusual in many respects . While the recorded
version is 4 : 03 long , it is composed of only two verses , each with chorus . The piece is also more instrument - driven than most songs of the period , and
with a much looser rhyme scheme .
</item 11>

<item 12>
A Whiter Shade of Pale
Lyrics ( edit ) Reid got the title and starting point for the song at a party . He overheard someone at the party saying to a woman , `` You 've turned a whiter
shade of pale '' , and the phrase stuck in his mind . The original lyrics had four verses , of which only two are heard on the original recording . The third
verse has been heard in live performances by Procol Harum , and more seldom also the fourth . The author of Procol Harum : Beyond the Pale , Claes Johansen ,
suggests that the song `` deals in metaphorical form with a male / female relationship which after some negotiation ends in a sexual act '' . This is supported
by Tim de Lisle in Lives of the Great Songs , who remarks that the lyrics concern a drunken seduction , which is described through references to sex as a form
of travel , usually nautical , using mythical and literary journeys . Other observers have also commented that the lyrics concern a sexual relationship .
</item 12>

<item 13>
Wade in the Water
Wade in the Water - wikipedia Wade in the Water Jump to : navigation , search This article is about the song . For the album by Ramsey Lewis , see Wade in the
Water ( album ) . This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( September 2016 ) ( Learn how and when to remove this template message ) `` Wade in the Water '' American
folk song Native language ( s ) English First publication New Jubilee Songs as Sung by the Fisk Jubilee Singers ( 1901 ) Catalogue ( s ) Roud 5439 Notable
performer ( s ) The Staple Singers , Ramsey Lewis ; etc . First released recording Title of the recording `` Good News Chariot 's Coming and Wade in the Water
'' Released ca .
</item 13>

<item 14>
Wade in the Water
2004 ) includes the chorus of `` Wade in the Water '' with the altered lyrics `` Straight from the Water , Straight from the water , children '' IIIrd Tyme Out
( The Best Durn Ride ) ( 2004 ) Mavis Staples ( Live : Hope at the Hideout ) ( 2008 ) J. Boykin ( Jesus Loves Me ) ( 2009 ) John Boutte , recorded for the film
Wade in the Water , Children ( see above ) Patty Griffin Downtown Church ( 2010 ) Cerys Matthews - `` Explorer '' ( 2011 ) Tedeschi Trucks Band Everybody 's
Talkin ' ( 2012 ) Aleksander Vinter sampled the first verse in a song of the same title ( 2012 ) Tina Savage The Son and the Soul ( 2013 ) Jamie N Commons
Spotify Sessions ( Jamie N Commons EP ) ( 2013 ) Frances Madden ( 2014 ) Sirena : the Sirens Out of the Blue ( 2014 ) PJ Harvey as an intro to `` River
Anacostia '' ( 2016 ) References ( edit ) ^ Jump up to : Steve Sullivan ( 17 May 2017 ) .
</item 14>

<item 15>
Wade in the Water
Other recordings include : The Charioteers ( Brunswick - Columbia 1939 ) Golden Gate Quartet ( 1946 ) Odetta The Tin Angel ( 1954 ) The Folksmiths with Joe
Hickerson ( 1958 ) Folkways F - 2407 Ella Jenkins and the Goodwill Spiritual Choir ( 1960 ) Johnny Griffin The Big Soul Band ( 1960 ) Bob Dylan Live 1961 --
2000 : Thirty - Nine Years of Great Concert Performances ( 2001 ) Judy Henske `` Judy Henske '' ( 1963 ) The Graham Bond Organisation ( 1965 ) The Staple
Singers ( 1965 ) Ramsey Lewis Trio ( 1966 ) Marlena Shaw ( 1966 ) Herb Alpert and the Tijuana Brass ( 1967 ) Billy Preston ( 1968 ) Big Mama Thornton ( 1968 )
Harvey Mandel Cristo Redentor ( 1968 ) The Chambers Brothers Love , Peace and Happiness ( 1969 ) CCS ( 1970 ) Alex Harvey ,
</item 15>

<item 16>
Wade in the Water
Encyclopedia of Great Popular Song Recordings . Rowman & Littlefield Publishers . p. 387 . ISBN 978 - 1 - 4422 - 5449 - 7 . Jump up ^ `` Wade in De Water '' .
Archived from the original on July 9 , 2008 . Retrieved January 11 , 2008 . Jump up ^ `` Archived copy '' . Archived from the original on 2008 - 07 - 24 .
Retrieved 2008 - 08 - 18 . Jump up ^ `` Pathways to Freedom Secrets : Signs and Symbols Music '' . Pathways.thinkport.org . Retrieved 2016 - 09 - 29 . Jump up ^
Robert Pruter ( 1992 ) . Chicago Soul . University of Illinois Press . p. 125 . ISBN 978 - 0 - 252 - 06259 - 9 . Jump up ^ `` Wade in the Water : A Must See
Film : Boston Globe '' . Wadeinthewater.com . Retrieved 2016 - 09 - 29 .
</item 16>

<item 17>
Wade in the Water
Retrieved 2016 - 09 - 29 . Jump up ^ `` Wade in the Water , Children ( DVD ) Elizabeth Wood , Gabriel Nussbaum '' . IndiePix Films . Retrieved 2016 - 09 - 29 .
Jump up ^ William Edward Burghardt Du Bois ( 1925 ) . Crisis . Crisis Publishing Company . Jump up ^ Robert M. Marovich ( 15 March 2015 ) . A City Called Heaven
: Chicago and the Birth of Gospel Music . University of Illinois Press . p. 135 . ISBN 978 - 0 - 252 - 09708 - 9 . Sources ( edit ) Waltz , Robert B ; David G.
Engle . `` Wade In The Water '' . The Traditional Ballad Index : An Annotated Bibliography of the Folk Songs of the English - Speaking World . Hosted by
California State University , Fresno , Folklore , 2007 . Further reading Jones , Arthur C. ( 2005 ) . Wade in the water : the wisdom of the spirituals ( 3rd ed
. ) .
</item 17>

<item 18>
In the Pines
In variants in which the song describes a confrontation , the person being challenged is always a woman . The folk version by the Kossoy Sisters asks , ``
Little girl , little girl , where 'd you stay last night ? Not even your mother knows . '' The reply to the question , `` Where did you get that dress / And
those shoes that are so fine ? '' from one version is , `` From a man in the mines / Who sleeps in the pines . '' The theme of a woman being caught doing
something she should not is thus also common to many variants . One variant , performed in the early twentieth century by the Ellison clan ( Ora Ellison ,
deceased ) in Lookout Mountain , Georgia , tells of a young Georgia girl who flees to the pines after being raped . Her rapist , a male soldier , is later
beheaded by the train . Some versions of the song also reference the Great Depression , with the `` black girl '' being a hobo on the move from the police , who
witnesses the murder of her father while train - jumping . She hides from this by sleeping in the pines , in the cold .
</item 18>

<item 19>
The verses call for strife and hatred to end, hope, joy, and universal peace to grow, and for God to save all. Around 1745, an anti-Jacobite verse prayed for
Field Marshal George Wade’s victory over rebellion, especially the Scots. Though not printed in the October 1745 *Gentleman’s Magazine*, it was documented by
Richard Clark in 1822 and recalled in the magazine in 1836 as a temporary verse remembered by someone born in 174
</item 19>

<item 20>
Wade in the Water
. Boulder , Colo. : Leave a Little Room . pp. 54 , 112 . ISBN 0976237709 . `` Music : Wade in the Water '' . Pathways to Freedom : Maryland & the Underground
Railroad Secrets : Signs and Symbols . Maryland Public Television . 2014 . Tobin , Jacqueline L. ; Dobard , Raymond G. ( 2011 ) . Hidden in plain view the
secret story of quilts and the underground railroad . New York , N.Y. : Anchor Books . p. 126 . ISBN 0307790568 .
</item 20>
=== END ITEM id=8ccffe0532d46a33 ===
