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

=== ITEM id=82483b5cba7b85ae ===
Gold sentences and facts:
Sentence 0: The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief , widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed .
  Fact 0.0: The first mention of the expression Apostles' Creed occurs in a letter of AD 390.
  Fact 0.1: The letter was from a synod in Milan.
  Fact 0.2: The expression Apostles' Creed may have been associated with a belief.
  Fact 0.3: The belief was widely accepted in the 4th century.
  Fact 0.4: The belief was that, under the inspiration of the Holy Spirit, each of the Twelve Apostles contributed an article of a creed.
Sentence 1: The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled '' . But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century .
  Fact 1.0: The title Symbolum Apostolicum (Symbol or Creed of the Apostles) appears for the first time in a letter.
  Fact 1.1: The letter was probably written by Ambrose.
  Fact 1.2: The letter was from a Council in Milan to Pope Siricius.
  Fact 1.3: The letter dates to about AD 390.
  Fact 1.4: The letter says: Let them give credit to the Creed of the Apostles, which the Roman Church has always kept and preserved undefiled.
  Fact 1.5: What existed at that time was not what is now known as the Apostles' Creed.
  Fact 1.6: What existed at that time was a shorter statement of belief.
  Fact 1.7: That shorter statement did not include the phrase maker of heaven and earth, for instance.
  Fact 1.8: The phrase maker of heaven and earth may have been inserted only in the 7th century.

Retrieved items:
<item 1>
Apostles' Creed
200 . Jump up ^ Roman Missal Apostles ' Creed , Wentworthville : Our Lady of Mount Carmel , 2011 , retrieved September 30 , 2016 . Jump up ^ `` Rite of Baptism
'' , Lutheran Service Book . Jump up ^ `` Baptismal Covenant I '' , The United Methodist Hymnal , p. 35 . Further reading ( edit ) Cannata , Raymond F. ;
Reitano , Joshua D. ( 2013 ) , Rooted : The Apostles ' Creed , Oro Valley , AZ : Doulos Resources , ISBN 978 - 1 - 937063 - 92 - 4 Lochman , Jan Milič ( 1999 )
, `` Apostles ' Creed '' , in Fahlbusch , Erwin , Encyclopedia of Christianity , 1 , Grand Rapids : Wm . B. Eerdmans , pp. 109 -- 10 , ISBN 0 - 8028 - 2413 - 7
External links ( edit ) Wikimedia Commons has media related to Apostles ' Creed .
</item 1>

<item 2>
Apostles' Creed
629 . Jump up ^ Grudem , Wayne A ( 2004 ) , Systematic Theology : An Introduction to Biblical Doctrine , Leicester , ENG ; Grand Rapids , MI : Inter-Varsity
Press ; Zondervan , p. 586 . Jump up ^ Smith , Michael G ( February 1 , 1985 ) , `` Troubador of the Kingdom '' , Christianity Today , p. 88 . Jump up ^ Powell
, Mark Allan ( 2002 ) , Encyclopedia of Contemporary Christian Music , Hendrickson , p. 615 , ISBN 1 - 56563 - 679 - 1 Jump up ^ Powell , Mark Allan ( 2002 ) ,
Encyclopedia of Contemporary Christian Music , Hendrickson , p. 696 , ISBN 1 - 56563 - 679 - 1 Jump up ^ `` I believe in God almighty '' , Hymnary . Jump up ^
`` Symbolum Fidei '' ( Faith symbol ) . Catechismus Catholicae Ecclesiae ( in Latin ) . Vatican . June 25 , 1992 . Retrieved August 5 , 2014 .
</item 2>

<item 3>
Apostles' Creed
Archived from the original on June 5 , 2011 . Retrieved May 19 , 2011 . ^ Jump up to : `` Apostles ' Creed '' , Dictionary of the Christian Church , Oxford
University Press , 2005 , p. 90 , ISBN 978 - 0 - 19 - 280290 - 3 . Jump up ^ Day , Gardiner Mumford ( 1963 ) , The Apostles ' Creed : an interpretation for
today , Scribner , p. 33 . Jump up ^ McGiffert , Arthur Cushman ( 2008 ) , The Apostles ' Creed : Its Origin , Its Purpose , and Its Historical Interpretation ,
p. 42 , ISBN 0 - 559 - 85199 - 5 . Jump up ^ Bettenson , Henry , ed. ( 1963 ) , Documents of the Christian Church ( 2nd ed . ) , London , p. 23 . Jump up ^
Lynch , Joseph ( 1992 ) , The Medieval Church , London and NY : Longman , p. 7 .
</item 3>

<item 4>
Apostles' Creed
7 . Jump up ^ Creeds of Christendom , with a History and Critical notes , II . The History of Creeds , Christian Classics Ethereal Library , July 13 , 2005 ,
retrieved May 19 , 2011 Jump up ^ Kelly , JND ( 1972 ) , Early Christian Creeds ( third ed . ) , London : Longman , Green & Co , pp. 398 -- 434 . Jump up ^
Bettenson , Henry ; Maunder , Chris ( 1999 ) , Documents of the Christian Church ( 3 ed . ) , New York : Oxford University Press , p. 26 . Jump up ^ `` Origin
of the Creed '' , Catholic Encyclopedia , New advent . Jump up ^ Trillhaas , Wolfgang , `` Creeds , Lutheran Attitude Toward '' , in Bodensieck , Julius , The
Encyclopedia of the Lutheran Church , A -- E , Minneapolis : Augsburg , p. 629 .
</item 4>

<item 5>
Apostles' Creed
καθεζόμενον ἐν δεξιᾷ θεοῦ πατρὸς παντοδυνάμου , ἐκεῖθεν ἐρχόμενον κρῖναι ζῶντας καὶ νεκρούς . Πιστεύω εἰς τò πνεῦμα τò ἅγιον , ἁγίαν καθολικὴν ἐκκλησίαν , ἁγίων
κοινωνίαν , ἄφεσιν ἁμαρτιῶν , σαρκὸς ἀνάστασιν , ζωὴν αἰώνιον .
</item 5>

<item 6>
Apostles' Creed
1 Evangelical Lutheran Worship 5.4. 2 Lutheran Service Book 5.4. 3 Church of Denmark 5.5 United Methodist Church 6 Liturgical use in Western Christianity 6.1
Catholic Church 6.1. 1 Rite of Baptism 6.1. 2 Profession of faith at Mass 6.1. 3 Use in the Divine Office 6.2 Anglican Communion 6.2. 1 Episcopal Church (
United States ) 6.3 Lutheran Church 6.4 Methodism 7 See also 8 Notes 9 References 10 Further reading 11 External links 11.1 English translations Origin ( edit )
The title Symbolum Apostolicum ( Symbol or Creed of the Apostles ) appears for the first time in a letter , probably written by Ambrose , from a Council in
Milan to Pope Siricius in about AD 390 `` Let them give credit to the Creed of the Apostles , which the Roman Church has always kept and preserved undefiled ''
.
</item 6>

<item 7>
Apostles' Creed
And all respond : Amen . Profession of faith at Mass ( edit ) Since the 2002 edition , the Apostles ' Creed is included in the Roman Missal with the indication
, `` Instead of the Niceno - Constantinopolitan Creed , especially during Lent and Easter time , the baptismal Symbol of the Roman Church , known as the
Apostles ' Creed , may be used . '' Previously the Nicene Creed was the only profession of faith that the Missal gave for use at Mass , except in Masses for
children ; but in some countries use of the Apostles ' Creed was already permitted . Use in the divine office ( edit ) In the 1962 Breviary , authorized by
Summorum Pontificum , the Apostles ' Creed is recited at Prime and Compline on certain days during Advent and Lent as part of the Preces , a series of versicles
and responses preceded by Kyrie , eleison ( `` Lord , have mercy '' ) and the Our Father . In prior editions , it was also said after the Our Father and Hail
Mary before Matins and Prime , and after Compline .
</item 7>

<item 8>
Apostles' Creed
and the life everlasting . Amen . and life everlasting . Amen . Articles 1 -- 12 ( edit ) Pelbartus Ladislaus of Temesvár assigned one special phrase to each
apostle : Peter ( No 1 ) , John ( No 2 ) , James , son of Zebedee ( No 3 ) , Andrew ( No 4 ) , Philip ( No 5a : descendit ad infernos ... ) , Thomas ( No 5b :
ascendit ad caelos ... ) , Bartholomew ( No 6 ) , Matthew ( No 7 ) , James , son of Alphaeus ( No 8 ) , Simon ( No 9 ) , Jude ( No 10 ) , Matthias ( No 11 -- 12
) . Articles 9 -- 10 ( edit ) Anabaptist theologians fought for believer 's baptism under reference to a biblical understanding of the creed : Leonhart : Which
of the articles of the creed deal with baptism ?
</item 8>

<item 9>
Apostles' Creed
June 25 , 1992 . Retrieved August 5 , 2014 . Jump up ^ Bird , Michael F. ( July 5 , 2016 ) . What Christians ought to believe : an introduction to Christian
doctrine through the Apostles ' Creed . New York City : HarperCollins . p. 185 . ISBN 978 - 0 - 310 - 52093 - 1 . Creeds of Christendom , with a History and
Critical notes , Volume II . The History of Creeds , CCEL , February 19 , 2009 , retrieved September 29 , 2016 . Jump up ^ `` Praying Together '' ( PDF ) .
English Language Liturgical Consultation. 1988 . p. 22 . Retrieved March 6 , 2017 . Jump up ^ `` English translation of the Apostles ' Creed '' . The Catechism
of the Catholic Church . Vatican . March 25 , 1997 . Retrieved April 26 , 2013 . Jump up ^ `` Part I , Section II '' .
</item 9>

<item 10>
Apostles' Creed
It has been argued nonetheless that it dates from the second half of the 5th century , though no earlier . Some have suggested that the Apostles ' Creed was
spliced together with phrases from the New Testament . For instance , the phrase `` descendit ad inferos '' ( `` he descended into hell '' ) echoes Ephesians 4
: 9 , `` κατέβη εἰς τὰ κατώτερα μέρη τῆς γῆς '' ( `` he descended into the lower , earthly regions '' ) . It is of interest that this phrase first appeared in
one of the two versions of Rufinus in AD 390 and then did not appear again in any version of the creed until AD 650 . This phrase and that on the communion of
saints are articles found in the Apostles ' Creed , but not in the Old Roman Symbol nor in the Nicene Creed . Musical settings ( edit ) Musical settings of the
Symbolum Apostolorum as a motet are rare .
</item 10>

<item 11>
Apostles' Creed
γεννηθέντα ἐκ Μαρίας τῆς παρθένου , παθόντα ἐπὶ Ποντίου Πιλάτου , σταυρωθέντα , θανόντα , καὶ ταφέντα , κατελθόντα εἰς τὰ κατώτατα , τῇ τρίτῃ ἡμέρᾳ ἀναστάντα
ἀπò τῶν νεκρῶν , ἀνελθόντα εἰς τοὺς οὐρανούς ,
</item 11>

<item 12>
Apostles' Creed
Anglican communion ( edit ) The Apostles ' Creed is used in the non-Eucharistic services of Matins and Evening Prayer ( Evensong ) . It is invoked after the
recitation or singing of the Canticles , and it is the only part of the services in which the congregation traditionally turns to face the altar , if they are
seated transversely in the quire . Episcopal Church ( United States ) ( edit ) The Episcopal Church uses the Apostles ' Creed as a Baptismal Covenant for those
who are to receive the Rite of Baptism . Regardless of age , candidates are to be sponsored by parents and / or godparents . Youths able to understand the
significance of the Rite may go through the ritual speaking for themselves . Younger children and infants rely on their sponsors to act upon their behalf . 1 .
The celebrant calls for the candidates for Baptism to be presented . 2 . The catechumen or sponsors state their request for Baptism . 3a .
</item 12>

<item 13>
Apostles' Creed
Ἀμήν . English translations ( edit ) Ecumenical version ( edit ) 15th - century Flemish tapestry illustrating the first four articles of the Creed The English
Language Liturgical Consultation ( ELLC ) is an international ecumenical group whose primary purpose is to provide ecumenically accepted texts for those who use
English in their liturgy . In 1988 it produced a translation of the Apostles ' Creed , distinguished among other things by its avoidance of the word `` his ''
in relation to God . The text is as follows : I believe in God , the Father almighty , creator of heaven and earth . I believe in Jesus Christ , God 's only Son
, our Lord , who was conceived by the Holy Spirit , born of the Virgin Mary , suffered under Pontius Pilate , was crucified , died , and was buried ; he
descended to the dead . On the third day he rose again ; he ascended into heaven , he is seated at the right hand of the Father , and he will come to judge the
living and the dead .
</item 13>

<item 14>
Apostles' Creed
Its basis appears to be the old Roman Creed known also as the Old Roman Symbol . Because of the early origin of its original form , it does not address some
Christological issues defined in the Nicene and other Christian Creeds . It thus says nothing explicitly about the divinity of either Jesus or the Holy Spirit .
This makes it acceptable to many Arians and Unitarians . Nor does it address many other theological questions which became objects of dispute centuries later .
The first mention of the expression `` Apostles ' Creed '' occurs in a letter of AD 390 from a synod in Milan and may have been associated with the belief ,
widely accepted in the 4th century , that , under the inspiration of the Holy Spirit , each of the Twelve Apostles contributed an article of a creed . Contents
( hide ) 1 Origin 2 Musical settings 3 Text in Latin 4 Text in Greek 5 English translations 5.1 Ecumenical version 5.2 Roman Catholic Church 5.2. 1 Articles 1
-- 12 5.2. 2 Articles 9 -- 10 5.3 Church of England 5.4 Lutheran Church 5.4.
</item 14>

<item 15>
Apostles' Creed
But what existed at that time was not what is now known as the Apostles ' Creed but a shorter statement of belief that , for instance , did not include the
phrase `` maker of heaven and earth '' , a phrase that may have been inserted only in the 7th century . This illumination from a 13th - century manuscript shows
the apostles writing the Creed , receiving inspiration from the Holy Spirit . The account of the origin of this creed , the forerunner and principal source of
the Apostles ' Creed , as having been jointly created by the Apostles under the inspiration of the Holy Spirit , with each of the twelve contributing one of the
articles , was already current at that time . The earlier text evolved from simpler texts based on Matthew 28 : 19 , part of the Great Commission , and it has
been argued that it was already in written form by the late 2nd century ( c. 180 ) .
</item 15>

<item 16>
Apostles' Creed
Apostles ' Creed - wikipedia Apostles ' Creed Jump to : navigation , search The rubric above this 13th - century illuminated manuscript translates `` twelve
articles of faith set out by twelve apostles '' . The Apostles ' Creed ( Latin : Symbolum Apostolorum or Symbolum Apostolicum ) , sometimes entitled Symbol of
the Apostles , is an early statement of Christian belief -- a creed or `` symbol '' . It is widely used by a number of Christian denominations for both
liturgical and catechetical purposes , most visibly by liturgical Churches of Western tradition , including the Catholic Church , Lutheranism and Anglicanism .
It is also used by Presbyterians , Methodists and Congregationalists . The Apostles ' Creed is Trinitarian in structure with sections affirming belief in God
the Father , Jesus Christ His Son and the Holy Spirit . The Apostles ' Creed was based on Christian theological understanding of the Canonical gospels , the
letters of the New Testament and to a lesser extent the Old Testament . Its basis appears to be the old Roman Creed known also as the Old Roman Symbol .
</item 16>

<item 17>
Apostles' Creed
See also ( edit ) Christianity portal Nicene Creed Chalcedonian Creed Lutheran Book of Worship Virgin birth of Jesus Passion of Jesus One , Holy , Catholic ,
and Apostolic Church Notes ( edit ) Jump up ^ Not in the sense that the word `` symbol '' has in modern English , but in the original meaning of the word ,
derived from `` Latin symbolum , sign , token , from Greek σύμβολον , token for identification ( by comparing with its counterpart ) , from συμβάλλειν , to
throw together , compare '' . Jump up ^ In a suggested revision of 1923 , this line has `` of the Holy Ghost '' . The Scottish Book of Common Prayer ( 1637 )
has `` which was conceived of the holy Ghost '' . This goes back to the 1559 Book of Common Prayer , which has `` whiche was conceived of the holy Ghost '' .
Jump up ^ This ecumenical version of the English Language Liturgical Consultation ( ELLC ) and its predecessor .
</item 17>

<item 18>
Apostles' Creed
180 ) . While the individual statements of belief that are included in the Apostles ' Creed -- even those not found in the Old Roman Symbol -- are found in
various writings by Irenaeus , Tertullian , Novatian , Marcellus , Rufinus , Ambrose , Augustine , Nicetas , and Eusebius Gallus , the earliest appearance of
what we know as the Apostles ' Creed was in the De singulis libris canonicis scarapsus ( `` Excerpt from Individual Canonical Books '' ) of St. Pirminius (
Migne , Patrologia Latina 89 , 1029 ff . ) , written between 710 and 714 . Bettenson and Maunder state that it is first from Dicta Abbatis Pirminii de singulis
libris canonicis scarapsus ( idem quod excarpsus , excerpt ) , c. 750 . This longer Creed seems to have arisen in what is now France and Spain . Charlemagne
imposed it throughout his dominions , and it was finally accepted in Rome , where the Old Roman Symbol or similar formulas had survived for centuries .
</item 18>

<item 19>
Apostles' Creed
Jump up ^ `` Part I , Section II '' . English translation of the Apostles ' Creed . Vatican . Archived from the original on May 14 , 2011 . Retrieved May 19 ,
2011 . Jump up ^ New English translations of Ordo Missae to be set to music ( PDF ) , Catholic Church in Australia , April 13 , 2010 , p. 5 , retrieved
September 28 , 2016 . Jump up ^ Sermones Pomerii de sanctis II . Pars aestivalis . Sermo XXVII. : Item in divisionis apostolorum festo . Hagenau 1499 . Cf .
Rufinus , `` Commentary on the Apostles ' Creed '' , newadvent.org , retrieved October 1 , 2016 , each contributing his several sentence to one common summary (
... ) . Jump up ^ Pipkin , H. Wayne ; Yoder , John Howard , eds. ( 1989 ) , Balthasar Hubmaier , theologian of Anabaptism , Scottdale , Pennsylvania : Herald
Press , p.
</item 19>

<item 20>
Apostles' Creed
Keith Getty and Kristyn Getty released an expression of the Apostles ' Creed under the title `` We Believe ( Apostle 's Creed ) '' on their 2016 album Facing a
Task Unfinished . Text in Latin ( edit ) Credo Ecclesiastical Latin pronunciation of the Creed Problems playing this file ? See media help . Credo in Deum
Patrem omnipotentem , Creatorem caeli et terrae , et in Iesum Christum , Filium Eius unicum , Dominum nostrum , qui conceptus est de Spiritu Sancto , natus ex
Maria Virgine , passus sub Pontio Pilato , crucifixus , mortuus , et sepultus , descendit ad infernos , tertia die resurrexit a mortuis , ascendit ad caelos ,
sedet ad dexteram Dei Patris omnipotentis , inde venturus est iudicare vivos et mortuos . Credo in Spiritum Sanctum , sanctam Ecclesiam catholicam , sanctorum
communionem , remissionem peccatorum , carnis resurrectionem , vitam aeternam . Amen .
</item 20>
=== END ITEM id=82483b5cba7b85ae ===

=== ITEM id=6ff8789cbb4a0097 ===
Gold sentences and facts:
Sentence 0: Tritonia (flame freesia) is a genus of flowering plants in the iris family first described as a genus in 1802.
  Fact 0.0: Tritonia, also called flame freesia, is a genus of flowering plants.
  Fact 0.1: Tritonia belongs to the iris family.
  Fact 0.2: Tritonia was first described as a genus in 1802.
Sentence 1: Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
  Fact 1.0: Phyteuma is a genus of flowering plants.
  Fact 1.1: Phyteuma is in the family Campanulaceae.
  Fact 1.2: Phyteuma is native to Europe.
  Fact 1.3: Phyteuma is native to Morocco.

Retrieved items:
<item 1>
Tritoniopsis
Tritoniopsis is a genus of flowering plants in the family Iridaceae, first described as a genus in 1926.

 The entire genus is endemic to Cape Province in South Africa.

 The genus name refers to the African genus "Tritonia" and is combined with the Greek word "opsis", meaning "look-alike".
</item 1>

<item 2>
Tritonia (plant)
Tritonia (flame freesia) is a genus of flowering plants in the iris family first described as a genus in 1802.

 They are naturally distributed across southern Africa, with a high concentration of species in Cape Province of western South Africa.

 The genus is closely related to the genus "Ixia".
</item 2>

<item 3>
Tricyrtis
Tricyrtis is a genus of Asian flowering plants in the lily family, with approximately 20 known species.

 The species are commonly known in English as toad lilies.

 The genus has a native range from the Himalayas to eastern Asia, including China, Japan, Philippines and Taiwan, and a few species are cultivated for their
ornamental qualities in other parts of the world.
</item 3>

<item 4>
Traubiinae
Traubiinae is a subtribe of plants classified under the tribe Hippeastreae.

 It belongs to the subfamily Amaryllidoideae of the Amaryllis family (Amaryllidaceae).
</item 4>

<item 5>
Vascular plant
Vascular plants (from Latin "vasculum": duct), also known as tracheophytes (from the equivalent Greek term "trachea") and also higher plants, form a large group
of plants (c. 308,312 accepted known species ) that are defined as those land plants that have lignified tissues (the xylem) for conducting water and minerals
throughout the plant.

 They also have a specialized non-lignified tissue (the phloem) to conduct products of photosynthesis.

 Vascular plants include the clubmosses, horsetails, ferns, gymnosperms (including conifers) and angiosperms (flowering plants).

 Scientific names for the group include Tracheophyta and Tracheobionta.
</item 5>

<item 6>
Colocasia
Colocasia is a genus of flowering plants in the family Araceae, native to southeastern Asia and the Indian subcontinent.

 Some species are widely cultivated and naturalized in other tropical and subtropical regions.

 Common names include tarul, karkala ko ganu, elephant-ear, taro, cocoyam, dasheen, chembu, champadhumpa, shavige gadde, and eddoe.

 Elephant-ear and cocoyam are also used for some other large-leaved genera in the Araceae, notably "Xanthosoma" and "Caladium".

 The generic name is derived from the ancient Greek word "kolokasion", which in the Greek botanist Dioscorides (1st century AD) meant the edible roots of both
"Colocasia esculenta" and "Nelumbo nucifera".

 It is thought that the edible roots of "Colocasia esculenta" have been cultivated in Asia for more than ten thousand years.

 The species "Colocasia esculenta" is an invasive species in wetlands along the American Gulf coast, where it threatens to displace native wetland plants.
</item 6>

<item 7>
Phyteuma
Phyteuma is a genus of flowering plants in the family Campanulaceae, native to Europe and Morocco.
</item 7>

<item 8>
Thonningia
Thonningia is a monotypic genus of flowering plants in the family Balanophoraceae containing the single species Thonningia sanguinea.

 It is distributed throughout much of southern and western Africa, particularly the tropical regions.

 Common names for the plant include ground pineapple.

 A familiar plant to humans, it has an extremely long list of common names in many African languages.

 Many names are inspired by the resemblance of the plant's inflorescence to a pineapple or palm tree.

 Some of the names can be translated as pineapple of the bush (from Anyi), duiker's kolanut (from Igala), and crown of the ground (from Yoruba).
</item 8>

<item 9>
Zygotritonia
Zygotritonia is a genus of herbaceous, perennial and bulbous plants in the Iris family (Iridaceae).

 It contains four species distributed in Tropical Africa.

 The genus name is derived from the word zygomorphic (meaning bilabiate), and the apparent resemblance to some species in the genus "Tritonia".
</item 9>

<item 10>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 10>

<item 11>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 11>

<item 12>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 12>

<item 13>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 13>

<item 14>
Caryophyllales
Caryophyllales ( ) is an order of flowering plants that includes the cacti, carnations, amaranths, ice plants, beets, and many carnivorous plants.

 Many members are succulent, having fleshy stems or leaves.
</item 14>

<item 15>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 15>

<item 16>
Dictyosperma
Dictyosperma is a monotypic genus of flowering plant in the palm family found in the Mascarene Islands in the Indian Ocean (Mauritius, Réunion and Rodrigues).

 The sole species, Dictyosperma album, is widely cultivated in the tropics but has been farmed to near extinction in its native habitat.

 It is commonly called princess palm or hurricane palm, the latter owing to its ability to withstand strong winds by easily shedding leaves.

 It is closely related to, and resembles, palms in the "Archontophoenix" genus.

 The genus is named from two Greek words meaning "net" and "seed" and the epithet is Latin for "white", the common color of the crownshaft at the top of the
trunk.
</item 16>

<item 17>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 17>

<item 18>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 18>

<item 19>
Clinantheae
Clinantheae is a tribe (in the family Amaryllidaceae, subfamily Amaryllidoideae), where it forms part of the Andean clade, one of two American clades.

 The tribe was described in 2000 by Alan Meerow "et al." as a result of a molecular phylogenetic study of the American Amaryllidoideae.

 This demonstrated that the Stenomesseae tribe, including the type genus "Stenomesson" was polyphyletic.

 Part of the tribe segregated with the Eucharideae and were submerged into it, while the other part formed a unique subclade.

 Since the type species of "Stenomesson" was not part of the second sublclade it was necessary to form a new name for the remaining species together with the
other genera that remained.

 This was "Clinanthus", the oldest name for these species, and consequently the tribe Clinantheae.
</item 19>

<item 20>
Conophytum
Conophytum is a genus of South African and Namibian succulent plants that belong to the Aizoaceae family.

 The name is derived from the Latin “conus” (cone) and Greek “phytum” (plant).

 The plants are also known as knopies (buttons), waterblasies (water blisters), sphaeroids, conos, cone plants, dumplings, or button plants.
</item 20>
=== END ITEM id=6ff8789cbb4a0097 ===

=== ITEM id=cb58c054022d4c6b ===
Gold sentences and facts:
Sentence 0: Natural Born Killers Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119 minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million
  Fact 0.0: Natural Born Killers has a theatrical release poster.
  Fact 0.1: Natural Born Killers was directed by Oliver Stone.
  Fact 0.2: Natural Born Killers was produced by Jane Hamsher.
  Fact 0.3: Natural Born Killers was produced by Don Murphy.
  Fact 0.4: Natural Born Killers was produced by Clayton Townsend.
  Fact 0.5: Natural Born Killers has a screenplay by Richard Rutowski.
  Fact 0.6: Natural Born Killers has a screenplay by Oliver Stone.
  Fact 0.7: Natural Born Killers has a screenplay by David Veloz.
  Fact 0.8: Natural Born Killers has a story by Quentin Tarantino.
  Fact 0.9: Natural Born Killers stars Woody Harrelson.
  Fact 0.10: Natural Born Killers stars Juliette Lewis.
  Fact 0.11: Natural Born Killers stars Robert Downey, Jr.
  Fact 0.12: Natural Born Killers stars Tommy Lee Jones.
  Fact 0.13: Natural Born Killers stars Tom Sizemore.
  Fact 0.14: Natural Born Killers has cinematography by Robert Richardson.
  Fact 0.15: Natural Born Killers was edited by Hank Corwin.
  Fact 0.16: Natural Born Killers was edited by Brian Berdan.
  Fact 0.17: Natural Born Killers was produced by Regency Enterprises.
  Fact 0.18: Natural Born Killers was distributed by Warner Bros.
  Fact 0.19: Natural Born Killers has a release date of August 26, 1994.
  Fact 0.20: Natural Born Killers has a running time of 119 minutes.
  Fact 0.21: Natural Born Killers is from the United States.
  Fact 0.22: Natural Born Killers has English, Japanese and Navajo languages.
  Fact 0.23: Natural Born Killers had a budget of $34 million.
  Fact 0.24: Natural Born Killers had a box office of $50.3 million.
Sentence 1: Natural Born Killers is a 1994 American satirical black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass murderers , and are irresponsibly glorified by the mass media .
  Fact 1.0: Natural Born Killers is a 1994 American satirical black comedy crime film.
  Fact 1.1: Natural Born Killers was directed by Oliver Stone.
  Fact 1.2: Natural Born Killers stars Woody Harrelson.
  Fact 1.3: Natural Born Killers stars Juliette Lewis.
  Fact 1.4: Natural Born Killers stars Robert Downey Jr.
  Fact 1.5: Natural Born Killers stars Tom Sizemore.
  Fact 1.6: Natural Born Killers stars Tommy Lee Jones.
  Fact 1.7: Natural Born Killers was released in the United States on August 26, 1994.
  Fact 1.8: The film tells the story of two victims of traumatic childhoods.
  Fact 1.9: The two victims became lovers.
  Fact 1.10: The two victims became mass murderers.
  Fact 1.11: The two victims are irresponsibly glorified by the mass media.

Retrieved items:
<item 1>
Natural Born Killers
Time Magazine . Retrieved 2008 - 11 - 23 . Jump up ^ Ebert , Roger ( August 26 , 1994 ) . `` Natural Born Killers '' . Chicago Sun - Times . Retrieved 2007 - 01
- 12 . Jump up ^ Hinson , Hal ( August 26 , 1994 ) . `` Natural Born Killers '' . The Washington Post . Retrieved 2007 - 01 - 12 . Jump up ^ Maslin , Janet (
August 26 , 1994 ) . `` Natural Born Killers ; Young Lovers With a Flaw That Proves Fatal '' . The New York Times . Retrieved 2007 - 01 - 12 . Jump up ^
Berardinelli , James . `` Natural Born Killers '' . ReelViews . Retrieved 2017 - 07 - 10 . Jump up ^ FILM ; With Video , ' Cut ! ' Need n't Be the Director 's
Final Word - New York Times . Nytimes.com ( 1996 - 04 - 14 ) .
</item 1>

<item 2>
Natural Born Killers
McClusky and his guards are then quickly massacred by hordes of inmates . Mickey and Mallory steal a van and kill the last guard ; Owen 's fate is unknown .
Escaping to a rural location , they give a final interview to Gale , whose ear they have seemingly removed ( implied , but as a camera track reveals ) , before
they tell him he must die also . He attempts various arguments to change their minds , finally appealing to their trademark practice of leaving one survivor ;
Mickey informs him they are leaving a witness to tell the tale , his camera . Gale accepts his fate and extends his arms as if on a cross as they shoot him dead
while his unattended camera continues to roll . The couple is shown several years later , in an RV , with Mickey driving and a pregnant Mallory watching their
two children play . Cast Main article : List of Natural Born Killers characters Woody Harrelson as Mickey Knox Juliette Lewis as Mallory Wilson Knox Robert
Downey , Jr. as Wayne Gale Tom Sizemore as Detective Jack Scagnetti Tommy Lee Jones as Warden Dwight McClusky Rodney Dangerfield as Ed Wilson Edie McClurg as
Mrs.
</item 2>

<item 3>
Natural Born Killers
The Guardian . London . May 16 , 2001 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly ( archived at Internet Archive ) , 2010 - 01 - 06 ,
Archived from the original on January 6 , 2010 , retrieved 2016 - 06 - 10 CS1 maint : Unfit url ( link ) Further reading Hamsher , Jane ( 1998 ) . Killer
Instinct . Broadway . Hanley , Jason . ( 2001 ) `` Natural Born Killers : Music and Image in Postmodern Film , '' in Postmodern Music / Postmodern Thought ,
Routledge . ed . Joseph Auner and Judy Lochhead , pp. 335 -- 359 . External links Wikiquote has quotations related to : Natural Born Killers Natural Born
Killers on IMDb Natural Born Killers at Box Office Mojo Natural Born Killers at Rotten Tomatoes Natural Born Killers at Metacritic `` Natural Born Killers :
Beyond Good and Evil '' , by Heidi Nelson Hochenedel , Ph. D .
</item 3>

<item 4>
Natural Born Killers
The first time is for the visceral experience , the second time is for the meaning . '' On his television show , his partner Gene Siskel agreed with him ,
adding extra praise to the scene featuring Rodney Dangerfield . Other critics found the film unsuccessful in its aims . Hal Hinson of The Washington Post
claimed that `` Stone 's sensibility is white - hot and personal . As much as he 'd like us to believe that his camera is turned outward on the culture , it 's
vividly clear that he ca n't resist turning it inward on himself . This would n't be so troublesome if Stone did n't confuse the public and the private . ''
Janet Maslin of The New York Times wrote , `` for all its surface passions , Natural Born Killers never digs deep enough to touch the madness of such events ,
or even to send them up in any surprising way . Mr. Stone 's vision is impassioned , alarming , visually inventive , characteristically overpowering . But it 's
no match for the awful truth . ''
</item 4>

<item 5>
Natural Born Killers
Stone considered it his road film , specifically naming Bonnie and Clyde as a source of inspiration . The famous death scene in Bonnie and Clyde used innovative
editing techniques provided by multiple cameras shot from different angles at different speeds ; this sporadic interchange between fast - paced and slow -
motion editing that concludes Arthur Penn 's film is used throughout the entirety of Natural Born Killers . Furthermore , both films fall under the road film
genre through their constant challenges of the society in which the characters live . While Bonnie and Clyde attempt to disintegrate the weakened economic and
social landscape of the 1930s , Mickey and Mallory try to free America from the overarching conventions which influence the common masses , primarily the media
. However , whilst Bonnie and Clyde concludes with a pessimistic outlook regarding individual freedom within the American sphere of influence , Oliver Stone
sees Natural Born Killers as having an optimistic finale . In Bonnie and Clyde , the police 's ambush of the couple exhibits the empirical control of law
enforcement over the individual . Natural Born Killers , however , ends with the couple symbolically destroying the mass media , as represented by Wayne Gale ,
and successfully fleeing together to live a relatively `` normal '' life .
</item 5>

<item 6>
Natural Born Killers
The two kill Mallory 's parents , but spare Kevin . Mallory 's father is beaten and then drowned in the fish tank while her mother is tied to her bed and set on
fire . Mickey and Mallory then go on the road together and get `` married '' on the side of a bridge , celebrating by taking a hostage . Furious with Mickey 's
notion that they have a threesome , Mallory drives to a nearby gas station , where she flirts with the mechanic . They begin to have sex on the hood of a car ,
but Mallory kills him when he recognizes her as a wanted killer . During this time , Mickey rapes the hostage . Part ii The pair continue their killing spree ,
ultimately claiming fifty - two victims in New Mexico , Arizona , and Nevada . Pursuing them is Detective Jack Scagnetti , who became obsessed with mass
murderers after witnessing his mother being shot and killed by Charles Whitman when he was eight . Beneath his heroic facade , he is a violent psychopath . The
audience witnesses Scagnetti violently strangle a prostitute to death . The killers are also followed by self - serving tabloid journalist Wayne Gale .
</item 6>

<item 7>
Natural Born Killers
Entertainment Weekly ranked the film as the eighth most controversial film ever . `` Copycat '' crimes Main article : Natural Born Killers copycat crimes From
almost the moment of its release , the film has been accused of encouraging and inspiring numerous murderers in North America , including the Heath High School
shooting and the Columbine High School massacre . Soundtrack Main article : Natural Born Killers ( soundtrack ) The soundtrack was released August 23 , 1994 by
Interscope Records . `` Waiting for the Miracle '' ( Edit ) -- Leonard Cohen `` Shitlist '' -- L7 `` Moon Over Greene County '' ( Edit ) -- Dan Zanes `` Rock N
Roll Nigger '' ( Flood Remix ) -- Patti Smith `` Sweet Jane '' ( Edit ) -- Cowboy Junkies `` You Belong to Me '' -- Bob Dylan `` The Trembler '' ( Edit ) --
Duane Eddy `` Burn '' -- Nine Inch Nails `` Route 666 '' -- BB Tone Brian Berdan featuring Robert Downey Jr .
</item 7>

<item 8>
Natural Born Killers
Notorious for its violent content and inspiring `` copycat '' crimes , the film was named the eighth most controversial film in history by Entertainment Weekly
in 2006 . Contents ( hide ) 1 Plot 1.1 Prologue 1.2 Part I 1.3 Part II 1.4 Part III 2 Cast 3 Production 4 Style 5 Release 5.1 Box office 5.2 Critical response 6
Controversies 6.1 Censorship 6.2 `` Copycat '' crimes 7 Soundtrack 8 See also 9 References 10 Further reading 11 External links Plot This article 's plot
summary may be too long or excessively detailed . Please help improve it by removing unnecessary details and making it more concise . ( November 2015 ) ( Learn
how and when to remove this template message ) Prologue Mickey Knox and his wife Mallory stop at a diner in the New Mexico desert . A duo of rednecks arrive and
one begins sexually harassing Mallory while she is dancing . She briefly encourages him before beating him to a pulp , screaming `` How sexy am I now , huh
flirty boy ? '' .
</item 8>

<item 9>
Natural Born Killers
( 2017 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=Natural_Born_Killers&oldid=819366442 '' Categories : 1994 films 1990s crime films 1990s
drama films American films American black comedy films American crime drama films American independent films American satirical films English - language films
Film duos Films about psychopaths Films directed by Oliver Stone Films set in the 1990s Films set in Arizona Films set in Illinois Films set in Indiana Films
set in New Mexico Films shot in multiple formats Films with live action and animation Incest in film Matricide in fiction Obscenity controversies in film
Patricide in fiction Regency Enterprises films Road movies Screenplays by Oliver Stone Screenplays by Quentin Tarantino Serial killer films Venice Grand Special
Jury Prize winners Warner Bros.
</item 9>

<item 10>
Natural Born Killers
The film was released in the United States on August 26 , 1994 . The film tells the story of two victims of traumatic childhoods who became lovers and mass
murderers , and are irresponsibly glorified by the mass media . The film is based on an original screenplay by Quentin Tarantino that was heavily revised by
writer David Veloz , associate producer Richard Rutowski , and director Stone ; Tarantino received story credit . Jane Hamsher , Don Murphy , and Clayton
Townsend produced the film , with Arnon Milchan , Thom Mount , and Stone as executive producers . The film was released theatrically on August 26 , 1994 in the
United States , February 24 , 1995 and premiered on Venice Film Festival on August 29 , 1994 . The film was a box office success , grossing over $50 million
against a production budget of $34 million , and received generally mixed to positive reviews from critics , who praised the cast 's performances , the movie 's
humor , plot , and combination of action and romance , but found the film much too violent and graphic .
</item 10>

<item 11>
Natural Born Killers
Nytimes.com ( 1996 - 04 - 14 ) . Retrieved on 2014 - 05 - 22 . Jump up ^ Natural Born Killers ( Unrated Director 's Cut ) ( Blu - ray ) : Woody Harrelson ,
Juliette Lewis , Tom Sizemore , Oliver Stone : Movies & TV . Amazon.com . Retrieved on 2014 - 05 - 22 . Jump up ^ `` ' Natural Born Killers ' Is Banned in
Ireland '' . NY Times . Retrieved 2013 - 05 - 26 . Jump up ^ `` Irish Film Institute - Natural Born Killers '' . Irish Film Institute . Retrieved 2013 - 05 - 26
. Jump up ^ ( 1 ) Archived March 19 , 2015 , at the Wayback Machine . Jump up ^ `` Natural Born Killers given video release '' . The Guardian . London . May 16
, 2001 .
</item 11>

<item 12>
Natural Born Killers
Wilson Ross Malinger as Kevin Wilson Russell Means as Warren Red Cloud , Sr. aka The Navajo Man Lanny Flaherty as Earl Evan Handler as David Balthazar Getty as
Gas station attendant Richard Lineback as Sonny Kirk Baltz as Roger Steven Wright as Dr.
</item 12>

<item 13>
Natural Born Killers
Dre `` Born Bad '' -- Juliette Lewis `` Fall of the Rebel Angels '' ( Edit ) -- Sergio Cervetti `` Forkboy '' -- Lard `` Batonga in Batongaville '' ( Edit ) --
`` A Warm Place '' ( Edit ) -- Nine Inch Nails `` Allah , Mohammad , Char , Yaar '' -- Nusrat Fateh Ali Khan `` The Future '' ( Edit ) -- Leonard Cohen `` What
Would U Do ? '' -- Tha Dogg Pound Tracks 10 , 13 , 18 , 20 , 23 , and 25 are assembled from various recordings and dialogue from the film . See also Film in the
United States portal 1990s portal Charles Starkweather References Jump up ^ `` NATURAL BORN KILLERS ( 18 ) '' . British Board of Film Classification . December
20 , 1994 . Retrieved September 25 , 2014 . ^ Jump up to : `` Natural Born Killers ( 1994 ) '' . Box Office Mojo. 1994 - 10 - 18 . Retrieved 2016 - 01 - 06 .
</item 13>

<item 14>
Natural Born Killers
Retrieved 2016 - 01 - 06 . Jump up ^ 25 Most Controversial Movies Ever , Entertainment Weekly , 9 June 2006 Jump up ^ Hamsher , Jane ( 1998 ) . Killer Instinct
. Broadway . pp. 48 -- 51 . ISBN 0 - 7679 - 0075 - 8 . ^ Jump up to : `` Oliver Stone Interview with Charlie Rose '' . Retrieved 2008 - 11 - 25 . Jump up ^
Fuller , Graham ( 1998 ) . `` Graham Fuller / 1993 '' . In Peary , Gerald . Quentin Tarantino : Interviews . University Press of Mississippi . pp. 57 -- 59 .
ISBN 1 - 57806 - 051 - 6 . ^ Jump up to : `` ' Chaos Rising : The Storm Around Natural Born Killers ' ( DVD Featurette ) '' . Jump up ^ Cadwalladr , Carole ( 18
July 2010 ) . `` Oliver Stone and the politics of film - making '' . The Observer . paragraph 19 .
</item 14>

<item 15>
Natural Born Killers
Natural Born Killers - Wikipedia Natural Born Killers Jump to : navigation , search Not to be confused with Natural Born Killaz . Natural Born Killers
Theatrical release poster Directed by Oliver Stone Produced by Jane Hamsher Don Murphy Clayton Townsend Screenplay by Richard Rutowski Oliver Stone David Veloz
Story by Quentin Tarantino Starring Woody Harrelson Juliette Lewis Robert Downey , Jr . Tommy Lee Jones Tom Sizemore Cinematography Robert Richardson Edited by
Hank Corwin Brian Berdan Production company Regency Enterprises Distributed by Warner Bros . Release date August 26 , 1994 ( 1994 - 08 - 26 ) Running time 119
minutes Country United States Language English Japanese Navajo Budget $34 million Box office $50.3 million Natural Born Killers is a 1994 American satirical
black comedy crime film directed by Oliver Stone and starring Woody Harrelson , Juliette Lewis , Robert Downey Jr. , Tom Sizemore , and Tommy Lee Jones . The
film was released in the United States on August 26 , 1994 .
</item 15>

<item 16>
Natural Born Killers
Tarantino had sold an option for his script to producers Jane Hamsher and Don Murphy for $10,000 after he had tried , and failed , to direct it himself for
$500,000 . Hamsher and Murphy subsequently sold the screenplay to Warner Bros. Around the same time , Oliver Stone was made aware of the script . He was keen to
find something more straightforward than his previous production , Heaven & Earth ; a difficult shoot which had left him exhausted , and he felt that Natural
Born Killers could be what he was looking for . David Veloz , associate producer Richard Rutowski , and Stone rewrote the script , keeping much of the dialogue
but changing the focus of the film from journalist Wayne Gale to Mickey and Mallory . The script was changed so much that as per WGA rules , Tarantino was
credited for the film 's story only . In a 1993 interview , Tarantino stated that he did not hold any animosity towards Stone , and that he wished the film well
; `` It 's not going to be my movie , it 's going to be Oliver Stone 's , and God bless him . I hope he does a good job with it .
</item 16>

<item 17>
Natural Born Killers
Style Natural Born Killers is shot and edited in a frenzied and psychedelic style consisting of black and white , animation , and other unusual color schemes ,
and employing a wide range of camera angles , filters , film stocks , lenses , and special effects . Much of the film is told via parodies of television shows ,
including a scene ( I Love Mallory ) presented in the style of a sitcom about a dysfunctional family . Commercials which were commonly on the air at the time of
the film 's release make brief , intermittent appearances . In his DVD director 's commentary , Stone goes into great detail about the look of the film ,
explaining scene by scene why a particular look was chosen for a particular scene . According to Hollywood.com , Natural Born Killers is a satirical crime film
, while Foster Hirsch deemed it `` the crime film as would - be social and cultural satire '' . Stone considered it his road film , specifically naming Bonnie
and Clyde as a source of inspiration .
</item 17>

<item 18>
Natural Born Killers
As Stone himself says , `` In its own way , Natural Born Killers is ultimately a very optimistic film about the future . It 's about freedom , and the ability
of every human being to get it . '' Release Box Office This section needs expansion . You can help by adding to it . ( November 2014 ) In its opening weekend ,
Natural Born Killers grossed a total of $11,166,687 in 1,510 theaters . As of January 12 , 2007 , the film had grossed a total of $50,282,766 domestically ,
compared to its $34 million budget . Critical response The film received a mixed critical response . As of December 1 , 2017 , the review aggregator Rotten
Tomatoes records an average response of 46 % , based on 37 reviews . However , Metacritic records a score of 74 out of 100 based on 20 reviews . Roger Ebert of
the Chicago Sun - Times gave the film four stars out of four and wrote , `` Seeing this movie once is not enough . The first time is for the visceral experience
, the second time is for the meaning . ''
</item 18>

<item 19>
Natural Born Killers
Jump up ^ `` Natural Born Killers '' . Hollywood.com . Retrieved August 21 , 2016 . Jump up ^ Hirsch , Foster ( 2004 ) . Detours and Lost Highways : A Map of
Neo-Noir . Hal Leonard Corporation . p. 266 . ISBN 161774784X . Jump up ^ Lavington , Stephen . Oliver Stone . London : Virgin Books , 2004 . Jump up ^ Leong ,
Ian , Mike Sell , and Kelly Thomas . `` Mad Love , Mobile Homes , and Dysfunctional Dicks . '' The Road Movie Book . Ed . Steven Cohan and Ina Rae Hark ( 1997 )
: 70 -- 89 . Jump up ^ `` Natural Born Killers '' . Box Office Mojo . Retrieved 2007 - 01 - 12 . Jump up ^ Corliss , Richard ( 1994 - 08 - 24 ) . `` Stone Crazy
'' . Time Magazine . Retrieved 2008 - 11 - 23 .
</item 19>

<item 20>
Natural Born Killers
Emil Reingold Pruitt Taylor Vince as Deputy Warden Kavanaugh Joe Grifasi as Deputy Sheriff Duncan Homolka Everett Quinton as Deputy Wurlitzer Marshall Bell as
Deputy Peter Crombie as Intense cop Grand L. Bush as Prison inmate Louis Lombardi as Deputy `` Sparky '' Dale Dye as Dale Wrigley Corey Everson as Mallory Knox
in TV reconstruction O - Lan Jones as Mabel James Gammon ( uncredited ) as Redneck buddy Mark Harmon ( uncredited ) as Mickey Knox in TV reconstruction Adrien
Brody and David Pasquesi ( uncredited ) as Gale 's cameramen Arliss Howard ( uncredited ) as Owen Traft , Mickey and Mallory 's Guardian angel / The Demon
Deleted scenes Ashley Judd as Grace Mulberry Rachel Ticotin as Prosecutor Wanda Bisbing Peter and David Paul as Simon and Norman Hun Denis Leary and Bret Hart
as Prison inmates Production Natural Born Killers was based upon a screenplay written by Quentin Tarantino , in which a married couple suddenly decide to go on
a killing spree .
</item 20>
=== END ITEM id=cb58c054022d4c6b ===

=== ITEM id=90dcf672ff7770f7 ===
Gold sentences and facts:
Sentence 0: Republic of Doyle is a Canadian comedy - drama television series set in St. John 's , Newfoundland and Labrador which aired on CBC Television from January 6 , 2010 to December 10 , 2014 .
  Fact 0.0: Republic of Doyle is a Canadian comedy-drama television series.
  Fact 0.1: Republic of Doyle is set in St. John's, Newfoundland and Labrador.
  Fact 0.2: Republic of Doyle aired on CBC Television.
  Fact 0.3: Republic of Doyle aired from January 6, 2010 to December 10, 2014.

Retrieved items:
<item 1>
Republic of Doyle
Sloan gets into trouble and Jake must bail her out by making a deal with Vick Saul . Even though she was not cleared by her therapist after having a panic
attack on duty , Leslie lends a hand to the Doyle clan to try and clear Jake 's name before it is too late . When Leslie 's past disobedience on the force comes
to light , she must work harder than ever to save her job . Jake 's murder conviction comes front and center as the season comes to a final close with all the
Doyle family trying to clear his name . Episodes ( edit ) Main article : List of Republic of Doyle episodes Season Episodes Originally aired First aired Last
aired 12 January 6 , 2010 ( 2010 - 01 - 06 ) April 7 , 2010 ( 2010 - 04 - 07 ) 13 January 12 , 2011 ( 2011 - 01 - 12 ) April 6 , 2011 ( 2011 - 04 - 06 ) 13
January 11 , 2012 ( 2012 - 01 - 11 ) April 4 ,
</item 1>

<item 2>
Republic of Doyle
The character name is evocative of the character name , Bobby Crocker , and the actor who played him , Kevin Dobson , in the classic television series Kojak (
1973 -- 78 ) , starring Telly Savalas . Production ( edit ) The show is filmed in and around St. John 's , Newfoundland and Labrador . The show 's star , Allan
Hawco , is also executive producer / showrunner / co-creator and head writer of the show . Other producers include John Vatcher ( exec producer ) , Rob Blackie
, Perry Chafe ( co-creator and writer ) and Michael Levine . In 2013 , Republic of Doyle aired a fictional crossover with another CBC Television crime drama ,
Murdoch Mysteries . With the two shows set over 100 years apart , Hawco appeared on the November 25 , 2013 episode of Murdoch Mysteries as Jacob Doyle , a 19th
- century ancestor of Jake Doyle , while Yannick Bisson appeared on the January 29 , 2014 episode of Republic of Doyle as Detective Bill Murdoch , a 21st -
century descendant of his regular character Detective William Murdoch .
</item 2>

<item 3>
Republic of Doyle
Season synopses ( edit ) Season one ( edit ) Premiering on January 6 , 2010 , the show introduces Allan Hawco as Jake Doyle and Sean McGinley as Mal Doyle as a
father and son pair of private investigators . The debut show also reveals relationship complications with Jake and his ex-wife Nikki and his new infatuation :
Leslie , the Inspector who works at the Royal Newfoundland Constabulary . While Jake tries to improve his relationship with Leslie , he discovers he may have
impregnated his ex-wife , but soon discovers the positive pregnancy test he found in her garbage can did not belong to her . After he realizes he is free from
the burden of having to deal with child - support , his relationship with Leslie develops as Nikki 's relationship with her new boyfriend grows . However ,
Leslie soon begins to decide whether her relationship with Jake will prove beneficial in the future . As Jake finalizes his divorce with Nikki , his
relationship status with Leslie improves to good friends . Yet Leslie 's focus quickly shifts to her new title as Sergeant after being promoted to the position
.
</item 3>

<item 4>
Republic of Doyle
On September 6 , 2016 , eOne will release Republic of Doyle - The Complete Series on DVD in Canada . Acorn Media has released the first two seasons on DVD in
the USA . In Region 4 , Beyond Home Entertainment has released the first two seasons on DVD in Australia . DVD name Ep # Release dates Region 1 ( CAN ) Region 4
The Complete First Season 12 November 16 , 2010 May 4 , 2011 The Complete Second Season 13 July 19 , 2011 April 4 , 2012 The Complete Third Season 13 November
20 , 2012 TBA The Complete Fourth Season 13 October 1 , 2013 TBA The Complete Fifth Season 16 September 30 , 2014 TBA The Complete Sixth Season 10 April 21 ,
2015 TBA The Complete Series 77 September 6 ,
</item 4>

<item 5>
Republic of Doyle
2015 TBA The Complete Series 77 September 6 , 2016 TBA International broadcasters ( edit ) Country Channel Premiere date South Africa Fox Entertainment 1 August
2010 United Kingdom Alibi 27 October 2010 Australia ABC2 ( season one ) 13th Street ( season two -- ) 6 November 2010 Brazil Globosat HD 11 November 2010
Estonia Fox Crime 11 September 2010 Serbia Fox Crime 14 October 2010 Bulgaria Fox Crime 4 December 2010 Poland TVP2 25 December 2012 Germany 13th Street 16
October 2013 United States CW Every Saturday and Sunday Netherlands 13th Street Until Friday 13 March 2015 , daily Monday - Friday Republic of Doyle is aired in
the USA on various stations via syndication . References ( edit ) Jump up ^ `` CBC winter season brings 3 new shows '' . cbc.ca , November 25 , 2009 . Jump up ^
`` Full Cast & Crew . '' IMDb . IMDb.com , n.d. Web . 17 Feb. 2014 . Jump up ^ `` Republic of Doyle renewed for 6th season '' .
</item 5>

<item 6>
Republic of Doyle
Republic of Doyle - wikipedia Republic of Doyle Jump to : navigation , search Republic of Doyle Genre Comedy - drama Police procedural Created by Allan Hawco
Malcolm MacRury Perry Chafe Starring Allan Hawco Seán McGinley Lynda Boyd Krystin Pellerin Mark O'Brien Marthe Bernard Bob Cole Opening theme `` Oh Yeah '' by
Great Big Sea Original language ( s ) English No. of seasons 6 No. of episodes 77 ( list of episodes ) Production Executive producer ( s ) Allan Hawco , John
Vatcher , Michael Levine Location ( s ) St. John 's , Newfoundland and Labrador , Canada Cinematography Malcolm Cross Running time 44 minutes Production company
( s ) Take the Shot Productions Fireworks ( seasons 1 - 2 ) Content Film ( season 3 - 6 ) Distributor Trifecta Entertainment & Media ( United States ) Release
Original network CBC Television Picture format 1080i ( HDTV ) Original release January 6 , 2010 -- December 10 , 2014 External links Website Republic of Doyle
is a Canadian comedy - drama television series set in St.
</item 6>

<item 7>
Republic of Doyle
Jump up ^ Newsome , Brad ( 6 January 2012 ) . `` Republic of Doyle , Friday , January 6 '' . The Sydney Morning Herald . Retrieved 17 January 2012 . Jump up ^
Daniel MacEachern ( 2013 - 04 - 17 ) . `` ' Republic of Doyle ' headed for U.S. '' The Telegram . Retrieved 2014 - 11 - 21 . External links ( edit ) Television
in Canada portal Official website Republic of Doyle on IMDb Retrieved from `` https://en.wikipedia.org/w/index.php?title=Republic_of_Doyle&oldid=837889899 ''
Categories : 2010 Canadian television series debuts CBC Television shows Culture of St.
</item 7>

<item 8>
Republic of Doyle
Contents ( hide ) 1 Cast 1.1 Main 1.2 Recurring 2 Characters 3 Production 4 Season synopses 4.1 Season One 4.2 Season Two 4.3 Season Three 4.4 Season Four 4.5
Season Five 4.6 Season Six 5 Episodes 6 Reception 6.1 Ratings 7 Awards and nominations 7.1 Canadian Cinema Editors Awards 7.2 Canadian Comedy Awards 7.3
Canadian Screen Awards 7.4 Gemini Awards 8 DVD releases 9 International broadcasters 10 References 11 External links Cast ( edit ) Main ( edit ) Allan Hawco --
Jake Doyle ( Seasons 1 -- 6 ) Seán McGinley -- Malachy Doyle ( Seasons 1 -- 6 ) Lynda Boyd -- Rose Miller ( Seasons 1 -- 6 ) Krystin Pellerin -- Leslie Bennett
( Seasons 1 -- 6 ) Rachel Wilson -- Dr. Nikki Renholds ( Main , Season 1 ; Recurring , Seasons 2 -- 6 ) Mark O'Brien -- Desmond `` Des '' Courtney ( Seasons 1
-- 6 ) Marthe Bernard -- Katrina `` Tinny '' Doyle (
</item 8>

<item 9>
Republic of Doyle
Jump up ^ `` Republic of Doyle , Season 2 '' . Amazon.com . Retrieved 2017 - 10 - 04 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 1 Television Series Drama Comedy
'' . Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` REPUBLIC OF DOYLE - SEASON 2 Television Series Drama Comedy '' .
Beyondhomeentertainment.com.au . Retrieved 2012 - 11 - 09 . Jump up ^ `` Republic of Doyle '' . TVSA. 2010 - 08 - 01 . Retrieved 2010 - 08 - 01 . Jump up ^ ``
UKTV enters Republic of Doyle '' ( Press release ) . C21 Media . 2010 - 08 - 26 . Retrieved 2010 - 08 - 26 . Jump up ^ `` ABC2 Programming Airdate : Republic of
Doyle ( episode one ) '' . ABC Television Publicity. 2010 - 11 - 20 . Jump up ^ Newsome , Brad ( 6 January 2012 ) .
</item 9>

<item 10>
Republic of Doyle
Rose gets in trouble with the police for carrying a gun . Tinny is bothered by the quickly growing relationship between Des and Chandra , a university student
of medicine . Kathleen , a newly introduced character that serves as Jake 's sister , is helped with her mothering issues by Rose . The two begin to progress in
their friendship . Des finds himself in a precarious position -- choosing between Tinny and Chandra . He decides to break up with Chandra and pursue a romance
with Tinny . Kathleen faces parenting issues at home . Des attempts to impress Jake by helping him in an investigation using his various connections , while
Allison jeopardizes the safety of the Doyle household with a mistake from her past . Mal becomes tied up in complications with his former wife while Tinny
obsesses over her death and Kathleen experiences troubles in their relations as a result of a poor decision in Kathleen 's history . George , an unappreciated
individual in the Republic , bothers Kathleen by scamming her , but Jake comes to the rescue and saves her from his tricks . The season ends with Tinny
discovering the identity of her father , which is not revealed to the viewers .
</item 10>
=== END ITEM id=90dcf672ff7770f7 ===
