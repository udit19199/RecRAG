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

=== ITEM id=f00306092ffc0979 ===
Gold sentences and facts:
Sentence 0: On the Origin of Species ( or more completely , On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the Struggle for Life ) , published on 24 November 1859 , is a work of scientific literature by Charles Darwin which is considered to be the foundation of evolutionary biology . Darwin 's book introduced the scientific theory that populations evolve over the course of generations through a process of natural selection . It presented a body of evidence that the diversity of life arose by common descent through a branching pattern of evolution . Darwin included evidence that he had gathered on the Beagle expedition in the 1830s and his subsequent findings from research , correspondence , and experimentation .
  Fact 0.0: The full title of On the Origin of Species is On the Origin of Species by Means of Natural Selection, or the Preservation of Favoured Races in the Struggle for Life.
  Fact 0.1: On the Origin of Species was published on 24 November 1859.
  Fact 0.2: On the Origin of Species is a work of scientific literature by Charles Darwin.
  Fact 0.3: On the Origin of Species is considered to be the foundation of evolutionary biology.
  Fact 0.4: Charles Darwin's book On the Origin of Species introduced the scientific theory that populations evolve over the course of generations.
  Fact 0.5: The scientific theory in On the Origin of Species holds that populations evolve through a process of natural selection.
  Fact 0.6: On the Origin of Species presented a body of evidence.
  Fact 0.7: The evidence in On the Origin of Species holds that the diversity of life arose by common descent.
  Fact 0.8: The evidence in On the Origin of Species holds that this common descent follows a branching pattern of evolution.
  Fact 0.9: Charles Darwin included evidence he had gathered on the Beagle expedition in the 1830s in On the Origin of Species.
  Fact 0.10: Charles Darwin included his subsequent findings from research in On the Origin of Species.
  Fact 0.11: Charles Darwin included his subsequent findings from correspondence in On the Origin of Species.
  Fact 0.12: Charles Darwin included his subsequent findings from experimentation in On the Origin of Species.
Sentence 1: On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print ( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means of Selection Followed by Fertilisation of Orchids
  Fact 1.0: On the Origin of Species has the author Charles Darwin.
  Fact 1.1: On the Origin of Species has the country United Kingdom of Great Britain and Ireland.
  Fact 1.2: On the Origin of Species is written in English.
  Fact 1.3: On the Origin of Species has the subject natural selection.
  Fact 1.4: On the Origin of Species has the subject evolutionary biology.
  Fact 1.5: On the Origin of Species was published on 24 November 1859 by John Murray.
  Fact 1.6: The title page of the 1859 edition of On the Origin of Species is shown.
  Fact 1.7: The media type of On the Origin of Species is print (hardback).
  Fact 1.8: On the Origin of Species has 502 pages.
  Fact 1.9: On the Origin of Species has OCLC number 352242.
  Fact 1.10: On the Origin of Species was preceded by On the Tendency of Species to form Varieties; and on the Perpetuation of Varieties and Species by Natural Means of Selection.
  Fact 1.11: On the Origin of Species was followed by Fertilisation of Orchids.

Retrieved items:
<item 1>
On the Origin of Species
His 1846 estimate that writing his `` big book '' would take five years proved optimistic . Events leading to publication : `` big book '' manuscript ( edit ) A
photograph of Alfred Russel Wallace ( 1823 -- 1913 ) taken in Singapore in 1862 An 1855 paper on the `` introduction '' of species , written by Alfred Russel
Wallace , claimed that patterns in the geographical distribution of living and fossil species could be explained if every new species always came into existence
near an already existing , closely related species . Charles Lyell recognised the implications of Wallace 's paper and its possible connection to Darwin 's work
, although Darwin did not , and in a letter written on 1 -- 2 May 1856 Lyell urged Darwin to publish his theory to establish priority . Darwin was torn between
the desire to set out a full and convincing account and the pressure to quickly produce a short paper . He met Lyell , and in correspondence with Joseph Dalton
Hooker affirmed that he did not want to expose his ideas to review by an editor as would have been required to publish in an academic journal .
</item 1>

<item 2>
On the Origin of Species
a Molecular Disease '' Fred Sanger Max Perutz John Kendrew Sydney Brenner Joshua Lederberg Walter Gilbert Kary Mullis Emmanuelle Charpentier Jennifer Doudna
Ecology Rachel Carson Frederic Clements Charles Elton Henry Gleason Arthur Tansley Eugenius Warming Ethology Niko Tinbergen Karl von Frisch Konrad Lorenz Frans
de Waal Jane Goodall Ivan Pavlov Related History of science Philosophy of biology Teleology Ethnobotany Eugenics History of the creation - evolution controversy
Human Genome Project Humboldtian science Natural history Natural philosophy Natural theology Relationship between religion and science Timeline of biology and
organic chemistry Category Commons Portal Evolutionary biology portal VIAF : 313683363 LCCN : n81105854 GND : 4303201 - 1 SELIBR : 261642 SUDOC : 031705685 BNF
: cb122870840 ( data ) NDL : 00627375 BNE : XX2039885 Retrieved from `` https://en.wikipedia.org/w/index.php?title=On_the_Origin_of_Species&oldid=836566097 ''
Categories : 1859 books 1859 in science Books about evolution
</item 2>

<item 3>
On the Origin of Species
By 1977 , it had appeared in an additional 18 languages . Content ( edit ) Title pages and introduction ( edit ) John Gould 's illustration of Darwin 's rhea
was published in 1841 . The existence of two rhea species with overlapping ranges influenced Darwin . Page ii contains quotations by William Whewell and Francis
Bacon on the theology of natural laws , harmonising science and religion in accordance with Isaac Newton 's belief in a rational God who established a law -
abiding cosmos . In the second edition , Darwin added an epigraph from Joseph Butler affirming that God could work through scientific laws as much as through
miracles , in a nod to the religious concerns of his oldest friends . The Introduction establishes Darwin 's credentials as a naturalist and author , then
refers to John Herschel 's letter suggesting that the origin of species `` would be found to be a natural in contradistinction to a miraculous process '' : WHEN
on board HMS Beagle , as naturalist , I was much struck with certain facts in the distribution of the inhabitants of South America , and in the geological
relations of the present to the past inhabitants of that continent .
</item 3>

<item 4>
On the Origin of Species
Published anonymously . Murray , Andrew ( 1860 ) , `` On Mr Darwin 's Theory of the Origin of Species '' , Proceedings of the Royal Society of Edinburgh , 4 :
274 -- 291 . Owen , Richard ( 1860 ) , `` Review of Darwin 's Origin of Species '' , Edinburgh Review , 3 ( April 1860 ) : 487 -- 532 . Published anonymously .
Wilberforce , Samuel ( 1860 ) , `` ( Review of ) On the Origin of Species , by means of Natural Selection ; or the Preservation of Favoured Races in the
Struggle for Life '' , Quarterly Review , 108 ( 215 : July 1860 ) : 225 -- 264 . Published anonymously . For further reviews , see Darwin Online : Reviews &
Responses to Darwin , Darwin Online , 10 March 2009 , retrieved 18 June 2009 External links ( edit ) Wikimedia Commons has media related to The Origin of
Species .
</item 4>

<item 5>
On the Origin of Species
On the Origin of species - wikipedia On the Origin of species Jump to : navigation , search `` Origin of Species '' redirects here . For other uses , see Origin
of Species ( disambiguation ) . On the Origin of Species The title page of the 1859 edition of On the Origin of Species Author Charles Darwin Country United
Kingdom of Great Britain and Ireland Language English Subject Natural selection Evolutionary biology Published 24 November 1859 ( John Murray ) Media type Print
( Hardback ) Pages 502 OCLC 352242 Preceded by On the Tendency of Species to form Varieties ; and on the Perpetuation of Varieties and Species by Natural Means
of Selection Followed by Fertilisation of Orchids Part of a series on Evolutionary biology Key topics ( show ) Introduction to evolution Common descent Evidence
of common descent Processes and outcomes ( show ) Population genetics Variation Diversity Mutation Natural selection Adaptation Polymorphism Genetic drift Gene
flow Speciation Adaptive radiation Co-operation Coevolution Divergence Convergence Parallel evolution Extinction Natural history ( show ) Origin of life History
of life Timeline of evolution Human evolution Phylogeny Biodiversity Biogeography Classification Evolutionary taxonomy Cladistics Transitional fossil Extinction
event History
</item 5>

<item 6>
On the Origin of Species
In the 1872 sixth edition `` On '' was omitted , so the full title is The origin of species by means of natural selection , or the preservation of favoured
races in the struggle for life . This edition is usually known as The Origin of Species . The 6th is Darwin 's final edition ; there were minor modifications in
the text of certain subsequent issues . See Freeman , R.B. `` The works of Charles Darwin : an annotated bibliographical handlist . '' In Van Wyhe , John , ed .
Darwin Online : On the Origin of Species , 2002 . Jump up ^ Desmond & Moore 1991 , p. 477 . Jump up ^ `` Darwin Manuscripts ( Digitised notes on Origin ) '' .
Cambridge Digital Library . Retrieved 24 November 2014 . Jump up ^ Mayr 1982 , pp. 479 -- 480 Jump up ^ Darwin 1872 , p. xiii Jump up ^ Aristotle , Physics ,
translated by Hardie , R.P. and Gayle , R.K.
</item 6>

<item 7>
On the Origin of Species
In a survey conducted by a group of academic booksellers , publishers and librarians in advance of Academic Book Week in the United Kingdom , On the Origin of
Species was voted the most influential academic book ever written . It was hailed as `` the supreme demonstration of why academic books matter '' and `` a book
which has changed the way we think about everything '' . See also ( edit ) Book : Evolution On the Origin of Species -- full text at Wikisource of the first
edition , 1859 The Origin of Species -- full text at Wikisource of the 6th edition , 1872 Charles Darwin bibliography History of biology History of evolutionary
thought History of speciation Modern evolutionary synthesis The Complete Works of Charles Darwin Online The Descent of Man , and Selection in Relation to Sex ,
published in 1871 ; his second major book on evolutionary theory . Transmutation of species Notes ( edit ) Jump up ^ Darwin 1859 , p. iii ^ Jump up to : Freeman
1977 ^ Jump up to : The book 's full original title was On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in the
Struggle for Life .
</item 7>

<item 8>
On the Origin of Species
190 , 200 -- 201 Jump up ^ Larson 2004 , pp. 88 -- 89 Jump up ^ Darwin & Costa 2009 , p. xvii Jump up ^ Crawford 1859 Jump up ^ Quammen 2006 , pp. 176 -- 181
Jump up ^ Darwin & Costa 2009 , p. ix ^ Jump up to : Carroll , Joseph ( 2003 ) . On the Origin of Species / Charles Darwin . Broadview Press . pp. 51 -- 52 .
ISBN 1 - 55111 - 337 - 6 . Following Darwin 's lead , most commentators cite this one passage as the only reference to man in the Origin , but they thus
overlook , as did Darwin himself , two sentences that are , in their own quiet way , even more effective . Jump up ^ Browne 2007 , p. 42 , quoting Darwin , C.R.
Notebook C ( February to July 1838 ) pp. 196 -- 197 `` Man in his arrogance thinks himself a great work worthy the interposition of a deity , more humble & I
believe truer to consider him created from animals . ''
</item 8>

<item 9>
On the Origin of Species
He used the term broadly , and as well as discussions of `` the several races , for instance , of the cabbage '' and `` the hereditary varieties or races of our
domestic animals and plants '' , there are three instances in the book where the phrase `` races of man '' is used , referring to races of humans . Publication
and subsequent editions ( edit ) On the Origin of Species was first published on Thursday 24 November 1859 , priced at fifteen shillings with a first printing
of 1250 copies . The book had been offered to booksellers at Murray 's autumn sale on Tuesday 22 November , and all available copies had been taken up
immediately . In total , 1,250 copies were printed but after deducting presentation and review copies , and five for Stationers ' Hall copyright , around 1,170
copies were available for sale . Significantly , 500 were taken by Mudie 's Library , ensuring that the book promptly reached a large number of subscribers to
the library .
</item 9>

<item 10>
On the Origin of Species
Darwin 's book introduced the scientific theory that populations evolve over the course of generations through a process of natural selection . It presented a
body of evidence that the diversity of life arose by common descent through a branching pattern of evolution . Darwin included evidence that he had gathered on
the Beagle expedition in the 1830s and his subsequent findings from research , correspondence , and experimentation . Various evolutionary ideas had already
been proposed to explain new findings in biology . There was growing support for such ideas among dissident anatomists and the general public , but during the
first half of the 19th century the English scientific establishment was closely tied to the Church of England , while science was part of natural theology .
Ideas about the transmutation of species were controversial as they conflicted with the beliefs that species were unchanging parts of a designed hierarchy and
that humans were unique , unrelated to other animals . The political and theological implications were intensely debated , but transmutation was not accepted by
the scientific mainstream . The book was written for non-specialist readers and attracted widespread interest upon its publication .
</item 10>

<item 11>
On the Origin of Species
Biodiversity Biogeography Classification Evolutionary taxonomy Cladistics Transitional fossil Extinction event History of evolutionary theory ( show ) Overview
Renaissance Before Darwin Darwin Origin of Species Before synthesis Modern synthesis Molecular evolution Evo - devo Current research History of speciation
History of paleontology ( timeline ) Fields and applications ( show ) Applications of evolution Biosocial criminology Ecological genetics Evolutionary
aesthetics Evolutionary anthropology Evolutionary computation Evolutionary ecology Evolutionary economics Evolutionary epistemology Evolutionary ethics
Evolutionary game theory Evolutionary linguistics Evolutionary medicine Evolutionary neuroscience Evolutionary physiology Evolutionary psychology Experimental
evolution Phylogenetics Paleontology Selective breeding Speciation experiments Sociobiology Systematics Universal Darwinism Social implications ( show )
Evolution as fact and theory Social effects Creation -- evolution controversy Objections to evolution Level of support Evolutionary biology portal Category Book
Related topics On the Origin of Species ( or more completely , On the Origin of Species by Means of Natural Selection , or the Preservation of Favoured Races in
the Struggle for Life ) , published on 24 November 1859 , is a work of scientific literature by Charles Darwin which is considered to be the foundation of
evolutionary biology .
</item 11>

<item 12>
On the Origin of Species
Published anonymously . Huxley , Thomas ( 1863 ) , Six Lectures to Working Men `` On Our Knowledge of the Causes of the Phenomena of Organic Nature '' (
Republished in Volume II of his Collected Essays , Darwiniana ) , retrieved 15 December 2006 Keynes , Richard , ed. ( 2000 ) , Charles Darwin 's Zoology Notes &
Specimen Lists from HMS Beagle , Cambridge University Press , ISBN 0 - 521 - 67350 - X Kreeft , Peter ( 2001 ) , Catholic Christianity , San Francisco :
Ignatius Press , ISBN 0 - 89870 - 798 - 6 Larson , Edward J. ( 2004 ) , Evolution : The Remarkable History of a Scientific Theory , New York : Modern Library ,
ISBN 0 - 8129 - 6849 - 2 Leifchild ( 1859 ) , `` Review of ' Origin ' '' , Athenaeum ( No. 1673 , 19 November 1859 ) , retrieved 22 November 2008 Lucas , John
R.
</item 12>

<item 13>
On the Origin of Species
December 1859 , pp. 188 -- 214 . Published anonymously . Gray , Asa ( 1860 ) , `` ( Review of ) The Origin of Species '' , Athenaeum ( 1710 : 4 August 1860 ) :
161 . Extract from Proceedings of the American Academy of Arts and Sciences 4 ( 1860 ) : 411 -- 415 . Huxley , Thomas Henry ( 1859 ) , `` Time and Life : Mr
Darwin 's Origin of Species '' , Macmillan 's Magazine , 1 : 142 -- 148 . Huxley , Thomas Henry ( 1859 ) , `` Darwin on the Origin of Species '' , The Times (
26 December 1859 ) : 8 -- 9 . Published anonymously . Jenkin , Fleeming ( 1867 ) , `` ( Review of ) The Origin of Species '' , North British Review , 46 ( June
1867 ) : 277 -- 318 . Published anonymously .
</item 13>

<item 14>
On the Origin of Species
The theory explains the diversity of living organisms and their adaptation to the environment . It makes sense of the geologic record , biogeography , parallels
in embryonic development , biological homologies , vestigiality , cladistics , phylogenetics and other fields , with unrivalled explanatory power ; it has also
become essential to applied sciences such as medicine and agriculture . Despite the scientific consensus , a religion - based political controversy has
developed over how evolution is taught in schools , especially in the United States . Interest in Darwin 's writings continues , and scholars have generated an
extensive literature , the Darwin Industry , about his life and work . The text of Origin itself has been subject to much analysis including a variorum ,
detailing the changes made in every edition , first published in 1959 , and a concordance , an exhaustive external index published in 1981 . Worldwide
commemorations of the 150th anniversary of the publication of On the Origin of Species and the bicentenary of Darwin 's birth were scheduled for 2009 . They
celebrated the ideas which `` over the last 150 years have revolutionised our understanding of nature and our place within it '' .
</item 14>

<item 15>
On the Origin of Species
2006.0171 , retrieved 5 January 2009 van Wyhe , John ( 2008 ) , Darwin : The Story of the Man and His Theories of Evolution , London : Andre Deutsch , ISBN 0 -
233 - 00251 - 0 van Wyhe , John ( 2009 ) , Charles Darwin : Gentleman Naturalist : A Biographical Sketch , The Complete Works of Charles Darwin Online ,
retrieved 6 June 2009 Further reading ( edit ) Browne , Janet ( 2007 ) , Darwin 's Origin of Species : A Biography , Grove Press , ISBN 978 - 0 - 87113 - 953 -
5 Malthus , Thomas Robert ( 1826 ) , An Essay on the Principle of Population : A View of its Past and Present Effects on Human Happiness ; with an Inquiry into
Our Prospects Respecting the Future Removal or Mitigation of the Evils which It Occasions , 1 ( 6th ed . ) , London : John Murray , retrieved 13 November 2017 (
Vol. 2 ) Reznick , David N.
</item 15>

<item 16>
Graph query row:
book: On the Origin of Species
person: Charles Darwin
relationship: CREATED
</item 16>

<item 17>
On the Origin of Species
Wikisource has original text related to this article : On the Origin of Species Library resources about On the origin of species Online books Resources in your
library Resources in other libraries The Complete Works of Charles Darwin Online : Table of contents , bibliography of On the Origin of Species -- links to text
and images of all six British editions of The Origin of Species , the 6th edition with additions and corrections ( final text ) , the first American edition ,
and translations into Danish , Dutch , French , German , Polish , Russian and Spanish . Online Variorum , showing every change between the six British editions
. On the Origin of Species on In Our Time at the BBC . On the Origin of Species , full text with embedded audio . Victorian Science Texts Darwin Correspondence
Project Home Page , University Library , Cambridge . On the Origin of Species eBook provided by Project Gutenberg View online at the Biodiversity Heritage
Library On the Origin of Species 1860 American edition , D Appleton and Company , New York , with front insert by H.E. Barker , Lincolniana .
</item 17>

<item 18>
On the Origin of Species
Darwin made extensive revisions to the sixth edition of the Origin ( this was the first edition in which he used the word `` evolution '' which had commonly
been associated with embryological development , though all editions concluded with the word `` evolved '' ) , and added a new chapter VII , Miscellaneous
objections , to address Mivart 's arguments . The sixth edition was published by Murray on 19 February 1872 as The Origin of Species , with `` On '' dropped
from the title . Darwin had told Murray of working men in Lancashire clubbing together to buy the 5th edition at fifteen shillings and wanted it made more
widely available ; the price was halved to 7 s 6 d by printing in a smaller font . It includes a glossary compiled by W.S. Dallas . Book sales increased from 60
to 250 per month .
</item 18>

<item 19>
On the Origin of Species
The second edition of 3,000 copies was quickly brought out on 7 January 1860 , and incorporated numerous corrections as well as a response to religious
objections by the addition of a new epigraph on page ii , a quotation from Charles Kingsley , and the phrase `` by the Creator '' added to the closing sentence
. During Darwin 's lifetime the book went through six editions , with cumulative changes and revisions to deal with counter-arguments raised . The third edition
came out in 1861 , with a number of sentences rewritten or added and an introductory appendix , An Historical Sketch of the Recent Progress of Opinion on the
Origin of Species , while the fourth in 1866 had further revisions . The fifth edition , published on 10 February 1869 , incorporated more changes and for the
first time included the phrase `` survival of the fittest '' , which had been coined by the philosopher Herbert Spencer in his Principles of Biology ( 1864 ) .
In January 1871 , George Jackson Mivart 's On the Genesis of Species listed detailed arguments against natural selection , and claimed it included false
metaphysics .
</item 19>

<item 20>
On the Origin of Species
That I do not discuss origin of man. -- That I do not bring in any discussions about Genesis &c , & only give facts , & such conclusions from them , as seem to
me fair . Darwin , C.R. proposed title page for Origin of species draft . ( 1859 ) APS - B - D25. L (. 38 ) Transcribed by Kees Rookmaaker , edited by John van
Wyhe ^ Jump up to : Desmond & Moore 2009 , p. 306 . Jump up ^ `` Letter 2439 -- Darwin , C.R. to Lyell , Charles , 30 March ( 1859 ) '' . Darwin Correspondence
Project . Retrieved 16 January 2017 . Jump up ^ `` Letter 2441 -- Darwin , C.R. to Murray , John ( b ) , 31 March ( 1859 ) '' . Darwin Correspondence Project .
Retrieved 16 January 2017 . Jump up ^ `` Letter 2443 -- Murray , John ( b ) to Darwin , C.R. , 1 April 1859 '' .
</item 20>
=== END ITEM id=f00306092ffc0979 ===

=== ITEM id=5464e530b812b3db ===
Gold sentences and facts:
Sentence 0: Life of Pi is a Canadian fantasy adventure novel by Yann Martel published in 2001 . The protagonist is Piscine Molitor `` Pi '' Patel , an Indian boy from Pondicherry who explores issues of spirituality and practicality from an early age . He survives 227 days after a shipwreck while stranded on a lifeboat in the Pacific Ocean with a Bengal tiger named Richard Parker .
  Fact 0.0: Life of Pi is a Canadian fantasy adventure novel.
  Fact 0.1: Life of Pi is a novel by Yann Martel.
  Fact 0.2: Life of Pi was published in 2001.
  Fact 0.3: The protagonist of Life of Pi is Piscine Molitor 'Pi' Patel.
  Fact 0.4: Piscine Molitor 'Pi' Patel is an Indian boy from Pondicherry.
  Fact 0.5: Piscine Molitor 'Pi' Patel explores issues of spirituality and practicality from an early age.
  Fact 0.6: Pi survives 227 days after a shipwreck.
  Fact 0.7: Pi is stranded on a lifeboat in the Pacific Ocean.
  Fact 0.8: Pi is stranded on the lifeboat with a Bengal tiger named Richard Parker.

Retrieved items:
<item 1>
Life of Pi
His father owns a zoo in Pondicherry . The livelihood provides the family with a relatively affluent lifestyle and some understanding of animal psychology . The
narrator describes how he acquired his full name , Piscine Molitor Patel , as a tribute to the swimming pool in France . After hearing schoolmates tease him by
transforming the first name into `` Pissing '' , he establishes the short form of his name as `` Pi '' when he starts secondary school . The name , he says ,
pays tribute to the irrational number which is the ratio of the circumference of a circle to its diameter . In recounting his experiences , Pi describes several
other unusual situations involving proper names : two visitors to the zoo , one a devout Muslim , and the other a committed atheist , bear identical names ; and
a 450 - pound tiger at the zoo bears the name Richard Parker as the result of a clerical error , in which human and animal names were reversed . Pi is raised as
a Hindu who practices vegetarianism . At the age of fourteen , he investigates Christianity and Islam , and decides to become an adherent of all three religions
, much to his parents ' dismay , saying he `` just wants to love God . ''
</item 1>

<item 2>
Life of Pi
at 19 : 47 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 2>

<item 3>
Life of Pi
At the 85th Academy Awards it won four awards from eleven nominations , including Best Director . Theatrical adaptations ( edit ) This novel has also been
adapted as a play by Keith Robinson , artistic director of the youth - oriented Twisting Yarn Theatre Company . Andy Rashleigh wrote the adaptation , which was
directed by Keith Robinson . The premier / original cast contained only six actors -- Tony Hasnath ( Pi ) , Taresh Solanki ( Richard Parker ) , Melody Brown (
Mother ) , Conor Alexander ( Father ) , Sanjay Shalat ( Brother ) and Mark Pearce ( Uncle ) . The play was produced at the Alhambra Theatre in Bradford ,
England , in 2003 . The company toured England and Ireland with the play in 2004 and 2007 . Keith Robinson also directed a second version of the play . He
brought some of his company to work with students of the BA ( Hons ) Drama , Applied Theatre and Education Course at the Central School of Speech and Drama .
The joint production was performed at the Minack Theatre , in Cornwall , England , in late June 2008 . It was well received by the press and community .
</item 3>

<item 4>
Life of Pi
The Review of Contemporary Fiction. 23 ( 1 ) . access - date = requires url = ( help ) Jump up ^ Krist , Gary ( 2002 - 07 - 07 ) . `` Taming the Tiger '' . The
New York Times . ISSN 0362 - 4331 . Retrieved 2017 - 03 - 07 . Jump up ^ `` Life of Pi author Martel hears from Obama '' . Saskatoon StarPhoenix . Winnipeg Free
Press . 8 April 2010 . Retrieved 6 September 2011 . Jump up ^ `` Life of Pi : The Illustrated Edition by Yann Martel and Tomislav Torjanac '' . The Sunday Times
. UK . 15 September 2007 . Archived from the original on 21 May 2009 . Retrieved 19 October 2010 . Jump up ^ Martel , Yann ( 15 April 2006 ) . `` A brush with
the art of Pi '' . The Sunday Times . UK . Archived from the original on 16 June 2011 .
</item 4>

<item 5>
Life of Pi
The themes of the books are also dissimilar , with Max and the Cats being an allegory for Nazism . In Life of Pi , 211 of 354 pages are devoted to Pi 's
experience in the lifeboat , compared to Max and the Cats , in which 17 of its 99 pages depict time spent in a lifeboat . Narrative structure ( edit ) According
to the reviewer Peter Yan , ' Life of Pi ' is told from two alternating points of view , the main character Pi in a flashback and Yann Martel himself , who is
the `` visiting writer '' ( Martel 101 ) interviewing Pi many years after the tiger in the boat story . This technique of the intrusive narrator adds the
documentary realism to the book , setting up , like a musical counter-point , the myth - making , unreliable narrator , Pi . The reader is left to ponder at the
end whether Pi 's story is an allegory of another set of parallel events . Setting ( edit ) The novel is a work of fiction set in the summer of 1977 that draws
on places and historical events in India .
</item 5>

<item 6>
Life of Pi
The cook amputates the sailor 's leg for use as fishing bait , then kills the sailor himself as well as Pi 's mother for food , and soon he is killed by Pi ,
who dines on him . The investigators note parallels between the two stories . They soon conclude that the hyena symbolizes the cook , the zebra the sailor , the
orangutan Pi 's mother , and the tiger represents Pi . Pi points out that neither story can be proven and neither explains the cause of the shipwreck , so he
asks the officials which story they prefer : the one without animals or the one with animals . They eventually choose the story with the animals . Pi thanks
them and says : `` And so it goes with God . '' The investigators then leave and file a report . Major themes ( edit ) Life is a story ( edit ) Life of Pi ,
according to Yann Martel , can be summarized in three statements : `` Life is a story ... You can choose your story ... A story with God is the better story .
'' A recurring theme throughout the novel seems to be believability .
</item 6>

<item 7>
Life of Pi
He spoke of being lonely and needing direction in his life , and found that writing the novel met this need . Richard Parker and shipwreck narratives ( edit )
The name of Martel 's tiger , Richard Parker , was inspired by a character in Edgar Allan Poe 's nautical adventure novel The Narrative of Arthur Gordon Pym of
Nantucket ( 1838 ) . In this book , Richard Parker is a mutineer who is stranded and eventually cannibalized on the hull of an overturned ship ( and there is a
dog aboard who is named Tiger ) . The author also had in mind another occurrence of the name , in the famous legal case R v Dudley and Stephens ( 1884 ) where a
shipwreck again results in the cannibalism of a cabin boy named Richard Parker , this time in a lifeboat . A third Richard Parker drowned in the sinking of the
Francis Spaight in 1846 , described by author Jack London , and later the cabin boy ( not Richard Parker ) was cannibalized . Having read about these events ,
Yann Martel thought , `` So many victimized Richard Parkers had to mean something . ''
</item 7>

<item 8>
Life of Pi
A recurring theme throughout the novel seems to be believability . Pi at the end of the book asks the two investigators `` If you stumble at mere believability
, what are you living for ? '' According to Gordon Houser there are two main themes of the book : `` that all life is interdependent , and that we live and
breathe via belief . '' Growth through adversity ( edit ) PBS has described Martel 's story as one of `` personal growth through adversity . '' The main
character learns that `` tigers are dangerous '' at a young age when his father forces him to watch the zoo 's Royal Bengal tiger patriarch , Mahisha , devour a
live goat . Later , after he has been reduced to eking out a desperate existence on the lifeboat with the company of a fully grown tiger , Pi develops `` alpha
'' qualities as he musters the strength , will and skills he needs to survive . Inspiration ( edit ) In a 2002 interview with PBS , Martel said `` I was sort of
looking for a story , not only with a small ' s ' but sort of with a capital ' S ' -- something that would direct my life . ''
</item 8>

<item 9>
Life of Pi
Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena . Frightened , Pi constructs a small raft out of rescue flotation devices ,
tethers it to the bow of the boat and makes it his place of retirement . He begins conditioning Richard Parker to take a submissive role by using food as a
positive reinforcer , and seasickness as a punishment mechanism , while using a whistle for signals . Soon , Pi asserts himself as the alpha animal , and is
eventually able to share the boat with his feline companion , admitting in the end that Richard Parker is the one who helped him survive his ordeal . Pi
recounts various events while adrift in the Pacific Ocean . At his lowest point , exposure renders him blind and unable to catch fish . In a state of delirium ,
he talks with a marine `` echo '' , which he initially identifies as Richard Parker having gained the ability to speak , but it turns out to be another blind
castaway , a Frenchman , who boards the lifeboat with the intention of killing and eating Pi , but is eventually killed by Richard Parker .
</item 9>

<item 10>
Life of Pi
Life of Pi - Wikipedia Life of Pi Jump to : navigation , search This article is about the novel by Yann Martel . For the film based on the novel and directed by
Ang Lee , see Life of Pi ( film ) . Life of Pi Life of Pi cover Author Yann Martel Original title Life of Pi Country Canada Language English Genre Fiction
Publisher Knopf Canada Publication date September 11 , 2001 ( Canada ) ISBN 0 - 676 - 97376 - 0 ( first edition , hardcover ) OCLC 46624335 Preceded by Self
Followed by Beatrice and Virgil Life of Pi is a Canadian fantasy adventure novel by Yann Martel published in 2001 . The protagonist is Piscine Molitor `` Pi ''
Patel , an Indian boy from Pondicherry who explores issues of spirituality and practicality from an early age . He survives 227 days after a shipwreck while
stranded on a lifeboat in the Pacific Ocean with a Bengal tiger named Richard Parker . The novel has sold more than ten million copies worldwide .
</item 10>

<item 11>
Life of Pi
Contents ( hide ) 1 Plot 1.1 Part one 1.2 Part two 1.3 Part three 2 Major themes 2.1 Life is a story 2.2 Growth through adversity 3 Inspiration 3.1 Richard
Parker and shipwreck narratives 3.2 Moacyr Scliar 4 Narrative structure 5 Setting 6 Characters 6.1 Piscine Molitor `` Pi '' Patel 6.2 Richard Parker 7 Reception
8 Adaptations 8.1 Illustrated edition 8.2 Film adaptation 8.3 Theatrical adaptations 9 References 10 Bibliography 11 External links Plot ( edit ) The novel
begins with a note from the author , which is an integral part of it . Unusually , the note describes entirely fictional events . It serves to establish and
enforce one of the book 's main themes : the relativity of truth . Life of Pi is subdivided into three sections : Part one ( edit ) In the first section , the
main character , by the name of Piscine Patel , an adult Canadian , reminisces about his childhood in India . His father owns a zoo in Pondicherry .
</item 11>

<item 12>
Life of Pi
Parker names the cub Thirsty after his enthusiasm when drinking from a nearby river . The paperwork that accompanies the shipment of the two tigers to Pi 's
family 's zoo in Pondicherry states that the cub 's name is `` Richard Parker '' and the hunter 's given name is `` Thirsty '' and his surname is `` None Given
'' , due to a mix - up with the names . Pi 's father finds the story so amusing that they continue to call the tiger `` Richard Parker '' . Reception ( edit )
Brian Bethune of Maclean 's describes Life of Pi as a `` head - scratching combination of dense religious allegory , zoological lore and enthralling adventure
tale , written with warmth and grace '' . Master Plots suggested that the `` central themes of Life of Pi concern religion and human faith in God '' . Reutter
said , `` So believable is Pi 's story telling that readers will be amazed . '' Gregory Stephens added that it `` achieves something more quietly spectacular .
'' Smith stated that there was `` no bamboozlement here . ''
</item 12>

<item 13>
Life of Pi
Some time later , Pi 's boat comes ashore on a floating island network of algae and inhabited by hundreds of thousands of meerkats . Soon , Pi and Richard
Parker regain strength , but the boy 's discovery of the carnivorous nature of the island 's plant life forces him to return to the ocean . Two hundred and
twenty - seven days after the ship 's sinking , the lifeboat washes onto a beach in Mexico , after which Richard Parker disappears into the nearby jungle
without looking back , leaving Pi heartbroken at the abrupt farewell . Part three ( edit ) The third part of the novel describes a conversation between Pi and
two officials from the Japanese Ministry of Transport , who are conducting an inquiry into the shipwreck . They meet him at the hospital in Mexico where he is
recovering . Pi tells them his tale , but the officials reject it as unbelievable . Pi then offers them a second story in which he is adrift on a lifeboat not
with zoo animals , but with the ship 's cook , a Taiwanese sailor with a broken leg , and his own mother .
</item 13>

<item 14>
Life of Pi
Canongate Books . 14 May 2002 . Archived from the original on 18 March 2008 . Retrieved 1 September 2010 . Jump up ^ Martel , Yann . `` How Richard Parker Came
to Get His Name '' . Amazon.com . Retrieved 1 September 2010 . Jump up ^ `` From the Author -- Yann Martel -- Powell 's Books '' . Powells.com . Archived from
the original on 14 January 2013 . Retrieved 30 December 2012 . Jump up ^ Mitgang , Herbert ( 11 July 1990 ) . `` Books of The Times ; Fleeing the Nazis With a
Jaguar That May Be Real '' . The New York Times . Retrieved 2 September 2010 . Jump up ^ Rohter , Larry ( 11 July 1990 ) . `` Tiger in a Lifeboat , Panther in a
Lifeboat : A Furor Over a Novel '' . The New York Times . Retrieved 2 September 2010 .
</item 14>

<item 15>
Life of Pi
`` The Life of Pi '' . The Christian Century . 120 ( 3 ) : 34 + . Retrieved 5 June 2013 . ^ Jump up to : `` Life of Pi ' Author Reveals to PBS ... org That The
Inspiration For His Best - Selling Book And Now Hit Film Came From A Little Known Book About A Shipwrecked German Boy '' . Retrieved 15 May 2013 . Jump up ^
Martel , Yann ( 11 November 2002 ) . `` Conversation : Life of PI '' . PBS NewsHour ( Interview ) . Interview with Ray Suarez . PBS . Retrieved 16 January 2015
. Jump up ^ Martel , Yann ( 27 October 2002 ) . `` Triumph of a castaway adrift in the sea of his imagination '' . The Sunday Times . UK . Retrieved 19 October
2010 . Jump up ^ Oldsaltblog.com Jump up ^ `` Yann Martel on tigers , cannibals and Edgar Alan Poe '' . Canongate Books . 14 May 2002 .
</item 15>

<item 16>
Life of Pi
wikipedia.org/w/index.php?title=Life_of_Pi&oldid=822164300 '' Categories : 2001 Canadian novels 2000s fantasy novels 1977 in fiction Novels by Yann Martel
Canadian fantasy novels Canadian magic realism novels Adventure novels Biographical novels Philosophical novels Novels about animals Novels set in India
Canadian novels adapted into plays Castaways in fiction Fictional works set in the Pacific Ocean Tigers in popular culture Metafictional novels Books about
spirituality Fiction with unreliable narrators Alfred A.
</item 16>

<item 17>
Life of Pi
He was named after a swimming pool in Paris , despite the fact that neither his mother nor his father particularly liked swimming . The story is told as a
narrative from the perspective of a middle - aged Pi , now married with his own family , and living in Canada . At the time of main events of the story , he is
sixteen years old . He recounts the story of his life and his 227 - day journey on a lifeboat when his ship sinks in the middle of the Pacific Ocean during a
voyage to North America . Richard Parker ( edit ) A Bengal tiger Richard Parker is a royal Bengal tiger who is stranded on the lifeboat with Pi when the ship
sinks . Richard Parker lives on the lifeboat with Pi and is kept alive with the food and water Pi delivers . Richard Parker develops a relationship with Pi that
allows them to coexist in their struggle . In the novel , a hunter named Richard Parker is hired to kill a panther thought to have killed seven people within
two months . Instead , he accidentally immobilizes a female Bengal tiger with tranquilizer darts while her cub escapes hiding in a bush . Parker names the cub
Thirsty after his enthusiasm when drinking from a nearby river .
</item 17>

<item 18>
Life of Pi
He tries to understand God through the lens of each religion , and comes to recognize benefits in each one . A few years later in 1977 , during the period when
Indian Prime Minister Indira Gandhi declares `` The Emergency '' , Pi 's father decides to sell the zoo and immigrate with his wife and sons to Canada . Part
two ( edit ) The second part of the novel begins with Pi 's family aboard the Tsimtsum , a Japanese freighter that is transporting animals from their zoo to
North America . A few days out of port from Manila , the ship encounters a storm and sinks . Pi manages to escape in a small lifeboat , only to learn that the
boat also holds a spotted hyena , an injured Grant 's zebra , and an orangutan named Orange Juice . Much to the boy 's distress , the hyena kills the zebra and
then Orange Juice . A tiger has been hiding under the boat 's tarpaulin : it 's Richard Parker , who had boarded the lifeboat with ambivalent assistance from Pi
himself some time before the hyena attack . Suddenly emerging from his hideaway , Richard Parker kills and eats the hyena .
</item 18>

<item 19>
Life of Pi
Jump up ^ Bethune , Brian ( 13 April 2010 ) . `` The missing half of Yann Martel 's new novel : His plan for his long - awaited follow - up to ' Life of Pi '
did n't quite work out '' . Maclean 's . Retrieved 31 August 2010 . Jump up ^ Cockeram , Paul ( November 2010 ) . `` Life of Pi '' . Master Plots 4 edition : 1
-- 3 . Jump up ^ Reutter , Vicki ( 2004 ) . `` Martel , Yann . Life of Pi '' . School Library Journal . access - date = requires url = ( help ) Jump up ^
Stephens , Gregory ( 14 May 2013 ) . `` Feeding tiger , finding God : science , religion , and ' the better story ' in Life of Pi '' . 1 . 14 . Jump up ^ Smith
, Jean ( 2003 ) . `` Yann Martel . Lif eof Pi '' . The Review of Contemporary Fiction. 23 ( 1 ) .
</item 19>

<item 20>
Life of Pi
The Patel Family 's discussions of the political situation refer to the Emergency period of the mid-1970s , when Indira Gandhi 's administration ruled by decree
, curtailed press freedoms , and imprisoned political opponents . Pondicherry is a former French colony in India . It does have an Indian Coffee House and
Botanical Gardens . The Botanical Garden had a zoo in 1977 but did not have any animals bigger than a deer . Munnar , the destination for the Patel family 's
vacation , is a small but popular hill station in Kerala . Madurai , also referenced in the novel , is a popular tourist and pilgrimage site in Tamil Nadu .
Characters ( edit ) Piscine Molitor `` Pi '' Patel ( edit ) He acquires layer after layer of diverse spirituality and brilliantly synthesizes it into a personal
belief system and devotional life that is breathtaking in its depth and scope . His youthful exploration into comparative religion culminates in a magnificent
epiphany of sorts . `` '' -- Phoebe Kate Foster of PopMatters Piscine Molitor Patel , known to all as just `` Pi '' , is the narrator and protagonist of the
novel .
</item 20>
=== END ITEM id=5464e530b812b3db ===

=== ITEM id=2431de73cc931048 ===
Gold sentences and facts:
Sentence 0:  Game included wild boar, and red, fallow and roe deer.
  Fact 0.0: Game included wild boar.
  Fact 0.1: Game included red deer.
  Fact 0.2: Game included fallow deer.
  Fact 0.3: Game included roe deer.
Sentence 1:  This common species is native to western Eurasia, but has been introduced to Antigua & Barbuda, Argentina, South Africa, Fernando Pó, São Tomé, Madagascar, Mauritius, Mayotte, Réunion, Seychelles, Comoro Islands, Morocco, Algeria, Tunisia, Cyprus, Israel, Cape Verde, Lebanon, Australia, New Zealand, Canada, the United States, the Falkland Islands, and Peru.
  Fact 1.0: The common species is native to western Eurasia.
  Fact 1.1: The common species has been introduced to Antigua & Barbuda, Argentina, South Africa, Fernando Pó, São Tomé, Madagascar, Mauritius, Mayotte, Réunion, Seychelles, Comoro Islands, Morocco, Algeria, Tunisia, Cyprus, Israel, Cape Verde, Lebanon, Australia, New Zealand, Canada, the United States, the Falkland Islands, and Peru.

Retrieved items:
<item 1>
Lame Deer, Montana
Lame Deer (Meaveʼhoʼeno in Cheyenne) is a census-designated place (CDP) in Rosebud County, Montana.

 The community is named after Miniconjou Lakota chief Lame Deer, who was killed by the U.S. Army in 1877 under a flag of truce south of the town.

 It is the tribal and government agency headquarters of the Northern Cheyenne Indian Reservation.

 This is the location of the Chief Dull Knife College and the annual Northern Cheyenne Powwow.
</item 1>

<item 2>
Deckenia (crab)
Deckenia is a genus of freshwater crabs from East Africa, in the family Potamonautidae, or sometimes in a family of its own, Deckeniidae.

 The genus was named by Hilgendorf after Karl Klaus von der Decken who collected the first examples during his expeditions to Africa.

 Both species live in swamps from Eyl in Somalia to Dar es Salaam, Tanzania, both in coastal areas and further inland.

 A third species, "Deckenia alluaudi", lives in the Seychelles, and has been transferred to a separate genus, "Seychellum".
</item 2>

<item 3>
Sri Lankan sambar deer
The Sri Lankan sambar deer ("Rusa unicolor unicolor") is a subspecies of sambar deer that lives in Sri Lanka.

 This subspecies is one of the largest sambar deer species with the largest antlers both in size and in body proportions.

 Large males weight up to 270–280 kg.

 Sri Lankan sambar live in lowland dry forests and mountain forests.

 Large herds of sambar deer roam the Horton Plains National Park, where it is the most common large mammal.
</item 3>

<item 4>
Ornithodoros savignyi
Ornithodoros savignyi aka Sand tampan or African eyed tampan or Kalahari sand tampan, is one of some 37 species in the genus "Ornithodoros" and is a soft tick
with a leathery, mammillated integument, causing paralysis and tampan toxicosis, two unrelated conditions.

 The sand tampan is an ectoparasite on humans, their livestock and wild animals, including birds and bats.

 Occurring in semi-desert areas of Africa, Saudi Arabia and other parts of the Persian Gulf, India, Sri Lanka and into Asia, it is able to survive for lengthy
periods without feeding, spending most of its life burrowed under sand or loose soil, often in wait for animals that rest or sleep under trees or in the lee of
rocks, but also in places where people or their animals congregate such as marketplaces, places of worship, cattle kraals and village squares.

 The timing of its activity is geared to coincide with that of potential hosts, but hot sunny conditions are usually avoided.
</item 4>

<item 5>
Forests of Australia
Australia has many forests of importance due to significant features, despite being one of the driest continents.

 Australia has approximately 123 million hectares of native forest, which represents about 16% of Australia's land area.

 The majority of Australia's trees are hardwoods, typically eucalypts, rather than softwoods like pine.

 While softwoods dominate some native forests, their total area is judged insufficient to constitute a major forest type in Australia's National Forest
Inventory.

 The Forests Australia website provides up-to-date information on Australia's forests.

 Detailed information on Australia's forests is available from Australia's State of the Forests Reports that are published every five years.
</item 5>

<item 6>
Hericium
Hericium is a genus of edible mushrooms in the Hericiaceae family.

 Species in this genus are white and fleshy and grow on dead or dying wood; fruiting bodies resemble a mass of fragile icicle-like spines that are suspended
from either a branched supporting framework or from a tough, unbranched cushion of tissue.

 This distinctive structure has earned "Hericium" species a variety of common names—monkey's head, lion's mane, and bear's head are examples.

 Taxonomically, this genus was previously placed within the order Aphyllophorales, but recent molecular studies now place it in the Russulales.
</item 6>

<item 7>
Wild boar
The wild boar ("Sus scrofa"), also known as the wild swine or Eurasian wild pig, is a suid native to much of Eurasia, North Africa, and the Greater Sunda
Islands.

 Human intervention has spread its distribution further, making the species one of the widest-ranging mammals in the world, as well as the most widely spread
suiform.

 Its wide range, high numbers, and adaptability mean that it is classed as least concern by the IUCN and it has become an invasive species in part of its
introduced range.

 The animal probably originated in Southeast Asia during the Early Pleistocene, and outcompeted other suid species as it spread throughout the Old World.
</item 7>

<item 8>
Moose
The moose (North America) or elk (Eurasia), "Alces alces", is the largest extant species in the deer family.

 Moose are distinguished by the broad, flat (or "palmate") antlers of the males; other members of the family have antlers with a dendritic ("twig-like")
configuration.

 Moose typically inhabit boreal forests and temperate broadleaf and mixed forests of the Northern Hemisphere in temperate to subarctic climates. Hunting and
other human activities have caused a reduction in the size of the moose's range over time.

 Moose have been reintroduced to some of their former habitats.

 Currently, most moose are found in Canada, Alaska, New England, Fennoscandia, Baltic States, and Russia.

 Their diet consists of both terrestrial and aquatic vegetation.

 The most common moose predators are the gray wolf along with bears and humans. Unlike most other deer species, moose are solitary animals and do not form
herds.

 Although generally slow-moving and sedentary, moose can become aggressive and move quickly if angered or startled.

 Their mating season in the autumn features energetic fights between males competing for a female.
</item 8>

<item 9>
Trans-Baikal conifer forests
The Trans-Baikal conifer forests ecoregion (WWF ID:PA0609) covers a 1,000 km by 1,000 km region of mountainous southern taiga stretching east and south from the
shores of Lake Baikal in the Southern Siberia region of Russia, and including part of northern Mongolia.

 Historically, the area has been called "Dauria", or Transbaikal ("the land beyond Lake Baikal").

 It is in the Palearctic ecozone (WWF System Biome), and mostly in the Boreal forests/taiga ecoregion with a subarctic, humid climate.

 It covers 200465 km2 .
</item 9>

<item 10>
Fallow deer
The fallow deer ("Dama dama") is a ruminant mammal belonging to the family Cervidae.

 This common species is native to western Eurasia, but has been introduced to Antigua & Barbuda, Argentina, South Africa, Fernando Pó, São Tomé, Madagascar,
Mauritius, Mayotte, Réunion, Seychelles, Comoro Islands, Morocco, Algeria, Tunisia, Cyprus, Israel, Cape Verde, Lebanon, Australia, New Zealand, Canada, the
United States, the Falkland Islands, and Peru.

 Some taxonomers include the rarer Persian fallow deer as a subspecies ("D. d. mesopotamica"), while others treat it as an entirely different species ("D.
mesopotamica").
</item 10>

<item 11>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 11>

<item 12>
White-bellied musk deer
The White-bellied musk deer or Himalayan musk deer ("Moschus leucogaster") is a musk deer species occurring in the Himalayas of Nepal, Bhutan, India, Pakistan
and China.

 It is listed as endangered by the IUCN because of overexploitation resulting in a probable serious population decline.
</item 12>

<item 13>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 13>

<item 14>
Visayan spotted deer
The Visayan spotted deer ("Rusa alfredi"), also known as the Philippine spotted deer, is a nocturnal and endangered species of deer located primarily in the
rainforests of the Visayan islands of Panay and Negros though it once roamed other islands such as Cebu, Guimaras, Leyte, Masbate, and Samar.

 It is one of three endemic deer species in the Philippines, although it was not recognized as a separate species until 1983.

 An estimated 2,500 mature individuals survived worldwide as of 1996, according to the IUCN, although it is uncertain of how many of them still survive in the
wild.

 The diet of the deer, which consists of a variety of different types of grasses, leaves, and buds within the forest, is the primary indicator of its habitat.

 Since 1991 the range of the species has severely decreased and is now almost co-extensive with that of the Visayan warty pig.
</item 14>

<item 15>
Red deer
The red deer ("Cervus elaphus") is one of the largest deer species.

 The red deer inhabits most of Europe, the Caucasus Mountains region, Asia Minor, Iran, parts of western Asia, and central Asia.

 It also inhabits the Atlas Mountains region between Morocco and Tunisia in northwestern Africa, being the only species of deer to inhabit Africa.

 Red deer have been introduced to other areas, including Australia, New Zealand, United States, Canada, Peru, Uruguay, Chile and Argentina.

 In many parts of the world, the meat (venison) from red deer is used as a food source.
</item 15>

<item 16>
Marsh deer
The marsh deer ("Blastocerus dichotomus") is the largest deer species from South America reaching a length of 2 m and a shoulder height of 1.2 m .

 It is found in Argentina, Bolivia, Peru, Brazil, Uruguay and Paraguay.

 Formerly found in much of tropical and subtropical South America, it ranged east of the Andes, south from the Amazon rainforest, west of the Brazilian Atlantic
rainforest and north of the Argentinian Pampa.

 Today it is largely reduced to isolated populations at marsh and lagoon zones in the Paraná, Paraguay, Araguaia and Guapore river basins.

 Small populations also occur in the southern Amazon, including Peru where protected in Bahuaja-Sonene National Park.

 It is listed as a vulnerable species by the IUCN and on CITES Appendix I.
</item 16>

<item 17>
Forests of Mara and Mondrem
The Forests of Mara and Mondrem were adjacent medieval forests in Cheshire, England, which in the 11th century extended to over 60 sqmi , stretching from the
Mersey in the north almost to Nantwich in the south, and from the Gowy in the west to the Weaver in the east.

 Mara and Mondrem were a hunting forest of the Norman Earls of Chester, established soon after 1071 by the first earl, Hugh d'Avranches.

 They might earlier have been an Anglo-Saxon hunting forest.

 Game included wild boar, and red, fallow and roe deer.
</item 17>

<item 18>
Indian muntjac
The Indian muntjac ("Muntiacus muntjak"), also called red muntjac and barking deer, is a common muntjac deer species in South and Southeast Asia.

 It is listed as Least Concern on the IUCN Red List.
</item 18>

<item 19>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 19>

<item 20>
Umba River (Tanzania)
The Umba River is located in northeastern Tanzania in Tanga Region.

 It rises in Schageiuforest (Shagayu) in the West Usambara Mountains at 2,000 m altitude and flows on the north side of the mountain range to the east.

 At Lelwa it empties the Mbalamu River, which comes from the extreme north of the Usambara Mountains, and the Mglumi River into the Umba.

 Just before the Umba flows into the Indian Ocean, it crosses the border to Kenya.

 The mouth itself marks the most eastern point on the border between Tanzania and Kenya, which was largely made in a straight line to the northwest towards Lake
Victoria in the 19th Century.

 On the upper reaches of the river in the mid-1960s rich deposits of precious stones, including sapphires and Spessartine, were discovered.

 Also on the river is the Umba River Game Reserve, a wildlife reserve that includes along with the Mkomazi Game Reserve, about 2,600 km².
</item 20>
=== END ITEM id=2431de73cc931048 ===
