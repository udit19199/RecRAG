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

=== ITEM id=2a5f7486939c69e2 ===
Gold sentences and facts:
Sentence 0: Costs are associated with particular goods using one of the several formulas , including specific identification , first - in first - out ( FIFO ) , or average cost . Costs include all costs of purchase , costs of conversion and other costs that are incurred in bringing the inventories to their present location and condition . Costs of goods made by the businesses include material , labor , and allocated overhead . The costs of those goods which are not yet sold are deferred as costs of inventory until the inventory is sold or written down in value .
  Fact 0.0: Costs are associated with particular goods using one of several formulas.
  Fact 0.1: The formulas include specific identification.
  Fact 0.2: The formulas include first-in first-out (FIFO).
  Fact 0.3: The formulas include average cost.
  Fact 0.4: Costs include all costs of purchase.
  Fact 0.5: Costs include all costs of conversion.
  Fact 0.6: Costs include other costs that are incurred in bringing the inventories to their present location and condition.
  Fact 0.7: Costs of goods made by businesses include material.
  Fact 0.8: Costs of goods made by businesses include labor.
  Fact 0.9: Costs of goods made by businesses include allocated overhead.
  Fact 0.10: Costs of goods which are not yet sold are deferred as costs of inventory.
  Fact 0.11: Costs of goods which are not yet sold are deferred until the inventory is sold.
  Fact 0.12: Costs of goods which are not yet sold are deferred until the inventory is written down in value.

Retrieved items:
<item 1>
Cost of goods sold
The loss of value where the goods are destroyed is accounted for as a loss , and the inventory is fully written off . Generally , such loss is recognized for
both financial reporting and tax purposes . However , book and tax amounts may differ under some systems . Alternative views ( edit ) Alternatives to
traditional cost accounting have been proposed by various management theorists . These include : Throughput Accounting , under the Theory of Constraints , under
which only Totally variable costs are included in cost of goods sold and inventory is treated as investment . Lean accounting , in which most traditional
costing methods are ignored in favor of measuring weekly `` value streams '' . Resource consumption accounting , which discards most current accounting concepts
in favor of proportional costing based on simulations . None of these views conform to U.S. Generally Accepted Accounting Principles or International Accounting
Standards , nor are any accepted for most income or other tax reporting purposes .
</item 1>

<item 2>
Cost of goods sold
Costs are associated with particular goods using one of the several formulas , including specific identification , first - in first - out ( FIFO ) , or average
cost . Costs include all costs of purchase , costs of conversion and other costs that are incurred in bringing the inventories to their present location and
condition . Costs of goods made by the businesses include material , labor , and allocated overhead . The costs of those goods which are not yet sold are
deferred as costs of inventory until the inventory is sold or written down in value . Contents ( hide ) 1 Overview 2 Importance of inventories 3 Cost of goods
for resale 4 Cost of goods made by the business 5 Identification conventions 6 Example 7 Write - downs and allowances 8 Alternative views 9 Other terms 10 See
also 11 References 12 Further reading 12.1 Formal guidance Overview ( edit ) Many businesses sell goods that they have bought or produced . When the goods are
bought or produced , the costs associated with such goods are capitalized as part of inventory ( or stock ) of goods . These costs are treated as an expense in
the period the business recognizes income from sale of the goods .
</item 2>

<item 3>
Cost of goods sold
Cost of goods sold may be the same or different for accounting and tax purposes , depending on the rules of the particular jurisdiction . Certain expenses are
included in COGS . Expenses that are included in COGS can not be deducted again as a business expense . COGS expenses include : The cost of products or raw
materials , including freight or shipping charges ; The cost of storing products the business sells ; Direct labor costs for workers who produce the products ;
and Factory overhead expenses . Depreciation Importance of inventories ( edit ) Inventories have a significant effect on profits . A business that makes or buys
goods to sell must keep track of inventories of goods under all accounting and income tax rules . An example illustrates why . Fred buys auto parts and resells
them . In 2008 , Fred buys $100 worth of parts . He sells parts for $80 that he bought for $30 , and has $70 worth of parts left . In 2009 , he sells the
remainder of the parts for $180 . If he keeps track of inventory , his profit in 2008 is $50 , and his profit in 2009 is $110 , or $160 in total .
</item 3>

<item 4>
Cost of goods sold (COGS) is the carrying cost of products sold during a period. It includes purchase or production costs—materials, direct labor, freight, and
allocated factory overhead—while unsold costs remain in inventory until sale or write-down. Costs are assigned using specific identification, FIFO, average
cost, or (where permitted) LIFO and other methods, affecting the timing of reported profit and inventory values. Inventory may be written down for damage,
obsolescence, or lower market value
</item 4>

<item 5>
Cost of goods sold
She calculates that the overhead adds 0.5 per hour to her costs . Thus , Jane has spent 20 to improve each machine ( 10 / 2 + 12 + ( 6 x 0.5 ) ) . She sells
machine D for 45 . Her cost for that machine depends on her inventory method . If she used FIFO , the cost of machine D is 12 plus 20 she spent improving it ,
for a profit of 13 . Remember , she used up the two 10 cost items already under FIFO . If she uses average cost , it is 11 plus 20 , for a profit of 14 . If she
used LIFO , the cost would be 10 plus 20 for a profit of 15 . In year 3 , Jane sells the last machine for 38 and quits the business . She recovers the last of
her costs . Her total profits for the three years are the same under all inventory methods . Only the timing of income and the balance of inventory differ .
Here is a comparison under FIFO , Average Cost , and LIFO : Cost of Goods Sold -- -- -- Profit -- -- -- Year Sales FIFO Avg .
</item 5>

<item 6>
Cost of goods sold
Cost of goods sold - wikipedia Cost of goods sold Jump to : navigation , search Accounting Historical cost Constant purchasing power Management Tax Major types
( show ) Auditing Cost Forensic Financial Fund Governmental Management Social Tax Key concepts ( show ) Accounting period Accrual Constant purchasing power
Economic entity Fair value Going concern Historical cost Matching principle Materiality Revenue recognition Unit of account Selected accounts ( show ) Assets
Cash Cost of goods sold Depreciation / Amortization Equity Expenses Goodwill Liabilities Profit Revenue Accounting standards ( show ) Generally - accepted
principles Generally - accepted auditing standards Convergence International Financial Reporting Standards International Standards on Auditing Management
Accounting Principles Financial statements ( show ) Annual report Balance sheet Cash - flow Equity Income Management discussion Notes to the financial
statements Bookkeeping ( show ) Bank reconciliation Debits and credits Double - entry system FIFO and LIFO Journal Ledger / General ledger T accounts Trial
balance Auditing ( show ) Financial Internal Firms Report People and organizations ( show ) Accountants Accounting organizations Luca Pacioli Development ( show
) History Research Positive accounting Sarbanes -- Oxley Act Business portal Cost of goods sold ( COGS ) refers to the carrying value of goods sold during a
particular period .
</item 6>

<item 7>
Cost of goods sold
Determining costs requires keeping records of goods or materials purchased and any discounts on such purchase . In addition , if the goods are modified , the
business must determine the costs incurred in modifying the goods . Such modification costs include labor , supplies or additional material , supervision ,
quality control and use of equipment . Principles for determining costs may be easily stated , but application in practice is often difficult due to a variety
of considerations in the allocation of costs . Cost of goods sold may also reflect adjustments . Among the potential adjustments are decline in value of the
goods ( i.e. , lower market value than cost ) , obsolescence , damage , etc . When multiple goods are bought or made , it may be necessary to identify which
costs relate to which particular goods sold . This may be done using an identification convention , such as specific identification of the goods , first - in -
first - out ( FIFO ) , or average cost . Alternative systems may be used in some countries , such as last - in - first - out ( LIFO ) , gross profit method ,
retail method , or combinations of these .
</item 7>

<item 8>
Cost of goods sold
If he deducted all the costs in 2008 , he would have a loss of $20 in 2008 and a profit of $180 in 2009 . The total is the same , but the timing is much
different . Most countries ' accounting and income tax rules ( if the country has an income tax ) require the use of inventories for all businesses that
regularly sell goods they have made or bought . Cost of goods for resale ( edit ) Cost of goods purchased for resale includes purchase price as well as all
other costs of acquisitions , excluding any discounts . Additional costs may include freight paid to acquire the goods , customs duties , sales or use taxes not
recoverable paid on materials used , and fees paid for acquisition . For financial reporting purposes such period costs as purchasing department , warehouse ,
and other operating expenses are usually not treated as part of inventory or cost of goods sold . For U.S. income tax purposes , some of these period costs must
be capitalized as part of inventory . Costs of selling , packing , and shipping goods to customers are treated as operating expenses related to the sale . Both
International and U.S.
</item 8>

<item 9>
Cost of goods sold
The average cost method relies on average unit cost to calculate cost of units sold and ending inventory . Several variations on the calculation may be used ,
including weighted average and moving average . First - In First - Out ( FIFO ) assumes that the items purchased or produced first are sold first . Costs of
inventory per unit or item are determined at the time made or acquired . The oldest cost ( i.e. , the first in ) is then matched against revenue and assigned to
cost of goods sold . Last - In First - Out ( LIFO ) is the reverse of FIFO . Some systems permit determining the costs of goods at the time acquired or made ,
but assigning costs to goods sold under the assumption that the goods made or acquired last are sold first . Costs of specific goods acquired or made are added
to a pool of costs for the type of goods . Under this system , the business may maintain costs under FIFO but track an offset in the form of a LIFO reserve .
Such reserve ( an asset or contra - asset ) represents the difference in cost of inventory under the FIFO and LIFO assumptions . Such amount may be different
for financial reporting and tax purposes in the United States .
</item 9>

<item 10>
Cost of goods sold
Horngren , Charles T. , et al. : Cost Accounting : A Managerial Emphasis ISBN 978 - 0 - 1329 - 6064 - 9 ASIN B00B6F3AWI . Kieso , Donald E ; Weygandt , Jerry J.
; and Warfield , Terry D. : Intermediate Accounting , Chapters 8 and 9 . ISBN 978 - 0 - 4705 - 8723 - 2 ASIN B006PKWD8G . Kinney , Michael R. : Cost Accounting
: Foundations and Evolutions . ISBN 978 - 1 - 1119 - 7172 - 4 . Lanen , William , et al. : `` Fundamentals of Cost Accounting . ISBN 978 - 0 - 0735 - 2711 - 6
ASIN B005MR88U0 . Walter , Larry : Principles of Accounting , Chapter 8 , Inventory . Formal guidance ( edit ) International Accounting Standards IAS 2 ,
Inventories . U.S.
</item 10>

<item 11>
Cost of goods sold
Other methods may be used to associate overhead costs with particular goods produced . Overhead rates may be standard rates , in which case there may be
variances , or may be adjusted for each set of goods produced . Identification conventions ( edit ) In some cases , the cost of goods sold may be identified
with the item sold . Ordinarily , however , the identity of goods is lost between the time of purchase or manufacture and the time of sale . Determining which
goods have been sold , and the cost of those goods , requires either identifying the goods or using a convention to assume which goods were sold . This may be
referred to as a cost flow assumption or inventory identification assumption or convention . The following methods are available in many jurisdictions for
associating costs with goods sold and goods still on hand : Specific identification . Under this method , particular items are identified , and costs are
tracked with respect to each item . This may require considerable recordkeeping . This method can not be used where the goods or items are indistinguishable or
fungible . Average cost . The average cost method relies on average unit cost to calculate cost of units sold and ending inventory .
</item 11>

<item 12>
Cost of goods sold
Her cost of goods sold depends on her inventory method . Under specific identification , the cost of goods sold is 10 + 12 , the particular costs of machines A
and C. If she uses FIFO , her costs are 20 ( 10 + 10 ) . If she uses average cost , her costs are 22 ( ( 10 + 10 + 12 + 12 ) / 4 x 2 ) . If she uses LIFO , her
costs are 24 ( 12 + 12 ) . Thus , her profit for accounting and tax purposes may be 20 , 18 , or 16 , depending on her inventory method . After the sales , her
inventory values are either 20 , 22 or 24 . After year end , Jane decides she can make more money by improving machines B and D. She buys and uses 10 of parts
and supplies , and it takes 6 hours at 2 per hour to make the improvements to each machine . Jane has overhead , including rent and electricity . She calculates
that the overhead adds 0.5 per hour to her costs .
</item 12>

<item 13>
Cost of goods sold
U.S. Internal Revenue Service Publication 334 , Tax Guide for Small Business , pages 27 -- 29 . U.S. Financial Accounting Standards Board ASC 330 . ( hide )
Accounting Type Financial accounting Cost accounting Statements Balance sheet Income statement Cash flow statement Terms Revenue Cost of goods sold Operating
expenses Capital expenditure Depreciation Gross profit Net profit Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_goods_sold&oldid=834402233 '' Categories : Inventory Accounting terminology Costs Sales Hidden categories :
All articles with dead external links Articles with dead external links from April 2018 Webarchive template wayback links Talk Contents About Wikipedia Deutsch
فارسی Bahasa Indonesia עברית Lietuvių 日本 語 Polski Русский Українська 中文 3 more Edit links This page was last edited on 5 April 2018 , at 14 : 57 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 13>

<item 14>
Cost of goods sold
Such amount may be different for financial reporting and tax purposes in the United States . Dollar Value LIFO . Under this variation of LIFO , increases or
decreases in the LIFO reserve are determined based on dollar values rather than quantities . Retail inventory method . Resellers of goods may use this method to
simplify recordkeeping . The calculated cost of goods on hand at the end of a period is the ratio of cost of goods acquired to the retail value of the goods
times the retail value of goods on hand . Cost of goods acquired includes beginning inventory as previously valued plus purchases . Cost of goods sold is then
beginning inventory plus purchases less the calculated cost of goods on hand at the end of the period . Example ( edit ) Jane owns a business that resells
machines . At the start of 2009 , she has no machines or parts on hand . She buys machines A and B for 10 each , and later buys machines C and D for 12 each .
All the machines are the same , but they have serial numbers . Jane sells machines A and C for 20 each . Her cost of goods sold depends on her inventory method
.
</item 14>

<item 15>
Cost of goods sold
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 15>

<item 16>
Cost of goods sold
Jump up ^ 26 USC 263A , 26 CFR 1.263 A-3 ( c ) Archived 2011 - 06 - 12 at the Wayback Machine ... Jump up ^ Presti & Naegele Newsletter FAQ : What is `` cost of
goods sold '' ? Jump up ^ IAS 2 , paragraph 11 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraphs 12 - 14 ; 26 USC 263A ( a ) ( 2 ) ... Jump up ^ ASC 330 -
10 - 30 - 10 . Jump up ^ ASC 330 - 10 - 30 - 9 . Jump up ^ IAS 2 , paragraph 24 . Jump up ^ ASC 330 - 10 - 35 ; IAS 2 , paragraphs 28 - 33 . Further reading (
edit ) Fox , Stephen C , Income Tax in the USA chapter 23 , 2013 edition ISBN 978 - 0 - 9851 - 8233 - 5 , ASIN B00BCSNOGG .
</item 16>

<item 17>
Cost of goods sold
Both International and U.S. accounting standards require that certain abnormal costs , such as those associated with idle capacity , must be treated as expenses
rather than part of inventory . Discounts that must be deducted from the costs of purchased inventory are the following : Trade discounts ( reduction in the
price of goods that a manufacturer or wholesaler provides to a retailer ) - includes a discount that is always allowed , regardless of the time of payment .
Manufacturer 's rebates -- is based on the dealer 's purchases during the year . Cash discounts ( a reduction in the invoice price that the seller provides if
the dealer pays immediately or within a specified time ) -- it may reduce COGS , or it may be treated separately as gross income . Value added tax is generally
not treated as part of cost of goods sold if it may be used as an input credit or otherwise recoverable from the taxing authority . Cost of goods made by the
business ( edit ) The cost of goods produced in the business should include all costs of production . The key components of cost generally include : Parts , raw
materials and supplies used , Labor , including associated costs such as payroll taxes and benefits , and Overhead of the business allocable to production .
</item 17>

<item 18>
Cost of goods sold
Materials and labor may be allocated based on past experience , or standard costs . Where materials or labor costs for a period exceed the expected amount of
standard costs , a variance . Such variances are then allocated among cost of goods sold and remaining inventory at the end of the period . Determining overhead
costs often involves making assumptions about what costs should be associated with production activities and what costs should be associated with other
activities . Traditional cost accounting methods attempt to make these assumptions based on past experience and management judgment as to factual relationships
. Activity based costing attempts to allocate costs based on those factors that drive the business to incur the costs . Overhead costs are often allocated to
sets of produced goods based on the ratio of labor hours or costs or the ratio of materials used for producing the set of goods . Overhead costs may be referred
to as factory overhead or factory burden for those costs incurred at the plant level or overall burden for those costs incurred at the organization level .
Where labor hours are used , a burden rate or overhead cost per hour of labor may be added along with labor costs . Other methods may be used to associate
overhead costs with particular goods produced .
</item 18>

<item 19>
Cost of goods sold
Most businesses make more than one of a particular item . Thus , costs are incurred for multiple items rather than a particular item sold . Determining how much
of each of these components to allocate to particular goods requires either tracking the particular costs or making some allocations of costs . Parts and raw
materials are often tracked to particular sets ( e.g. , batches or production runs ) of goods , then allocated to each item . Labor costs include direct labor
and indirect labor . Direct labor costs are the wages paid to those employees who spend all their time working directly on the product being manufactured .
Indirect labor costs are the wages paid to other factory employees involved in production . Costs of payroll taxes and fringe benefits are generally included in
labor costs , but may be treated as overhead costs . Labor costs may be allocated to an item or set of items based on timekeeping records . Costs of materials
include direct raw materials , as well as supplies and indirect materials . Where non-incidental amounts of supplies are maintained , the taxpayer must keep
inventories of the supplies for income tax purposes , charging them to expense or cost of goods sold as used rather than as purchased .
</item 19>

<item 20>
Cost of goods sold
Other terms ( edit ) Net sales = gross sales -- ( customer discounts , returns , and allowances ) Gross profit = net sales -- cost of goods sold Operating
profit = gross profit -- total operating expenses Net profit = operating profit -- taxes -- interest Net profit = net sales -- cost of goods sold -- operating
expense -- taxes -- interest See also ( edit ) Cost of Revenue Inventory Average cost method List of business and finance abbreviations Accounting standards
Income tax in the USA References ( edit ) Jump up ^ U.S. Financial Accounting Standards Board ( FASB ) Accounting Standards Codification ASC 330 - 10 - 30 - 1 ;
International Accounting Standards IAS 2 , paragraph 10 . Jump up ^ IAS 2 , paragraph 34 . Jump up ^ This includes manufacturing from parts or raw materials .
Jump up ^ ASC 330 - 10 - 30 - 2 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraph 11 .
</item 20>
=== END ITEM id=2a5f7486939c69e2 ===

=== ITEM id=fecc2f761364ad9c ===
Gold sentences and facts:
Sentence 0: The Australian women's national soccer team represents Australia in international women's soccer at the senior level.
  Fact 0.0: The Australian women's national soccer team represents Australia in international women's soccer.
  Fact 0.1: The Australian women's national soccer team represents Australia at the senior level.
Sentence 1:  The team's official nickname is the Matildas (from the Australian folk song "Waltzing Matilda"), having been known as the Female Socceroos before 1995.
  Fact 1.0: The Australian women's national soccer team's official nickname is the Matildas.
  Fact 1.1: The nickname Matildas comes from the Australian folk song "Waltzing Matilda".
  Fact 1.2: The Australian women's national soccer team was known as the Female Socceroos before 1995.
Sentence 2: "Waltzing Matilda" is Australia's best-known bush ballad, and has been described as the country's "unofficial national anthem".
  Fact 2.0: "Waltzing Matilda" is Australia's best-known bush ballad.
  Fact 2.1: "Waltzing Matilda" has been described as the country's "unofficial national anthem."

Retrieved items:
<item 1>
1929–30 British Home Championship
The 1929-30 British Home Championship was an edition of the annual international football tournament played between the British Home Nations.

 1930 was the year in which the tournament finally gained a serious rival as the premier international football competition, with the inception of the 1930 FIFA
World Cup, held in Uruguay.

 The Home Nations were not however members of FIFA due to disputes over the growing professionalism in continental and South American football.

 As a result, they were not able to attend and indicated that even if they were invited they would have no interest in attending, deeming foreign opposition too
weak for serious contest.

 It is interesting to speculate what would have happened had the Home Nations entered the tournament, especially as the tide of world football was changing
against Britain.

 The England team, which dominated the 1930 championship, had lost to Spain the year before in the first defeat by a foreign football team, and in the same year
they only managed draws with Germany and Austria.

 The Scottish side, which had won most of the previous ten championships, was likewise unprepared, only playing its first game outside the British Isles in
1929, and being heavily defeated on tour in 1931 by both the Austrians and the Italians.
</item 1>

<item 2>
RPA &amp; The United Nations of Sound
The band played in Australia also during the Splendour in the Grass Festival in late July.

 The band's debut album as Richard's backing lineup, entitled "United Nations of Sound", was released on 19 July 2010.

 "Born Again", the first proper single, was officially released the same day of the album as a digital download.
</item 2>

<item 3>
San Antonio International
San Antonio International was an American soccer club based in San Antonio, Texas that was a member of the Lone Star Soccer Alliance.
</item 3>

<item 4>
The collection surveys football cups, national teams, clubs and collegiate leagues, plus surfing and baseball events and the European Environment Agency.
Highlights include the 92-club English EFL Cup; Trinidad and Tobago’s First Citizens Cup; East Asian men’s and women’s championships; the FIFA Women’s World
Cup; and histories of women’s teams from Gambia, Togo and Australia. It also covers Nordic women’s championships, the 1929–30 Home Championship, Real Sociedad
and its
</item 4>

<item 5>
Gambia women's national football team
The Gambia women's national football team represents the Gambia in international football competition.

 The team, however, has not competed in a match recognised by FIFA, the sport's international governing body, despite that organised women's football has been
played in the country since 1998.

 The Gambia has two youth teams, an under-17 side that has competed in FIFA U-17 Women's World Cup qualifiers, and an under-19 side that withdrew from regional
qualifiers for an under-19 World Cup.

 The development of a national team faces challenges similar to those across Africa, although the national football association has four staff members focusing
on women's football.
</item 5>

<item 6>
Forests of Australia
Australia has many forests of importance due to significant features, despite being one of the driest continents.

 Australia has approximately 123 million hectares of native forest, which represents about 16% of Australia's land area.

 The majority of Australia's trees are hardwoods, typically eucalypts, rather than softwoods like pine.

 While softwoods dominate some native forests, their total area is judged insufficient to constitute a major forest type in Australia's National Forest
Inventory.

 The Forests Australia website provides up-to-date information on Australia's forests.

 Detailed information on Australia's forests is available from Australia's State of the Forests Reports that are published every five years.
</item 6>

<item 7>
Anigozanthos manglesii
Anigozanthos manglesii, commonly known as the red-and-green kangaroo paw, Mangles kangaroo paw, Kurulbrang(Noongar) is a plant species endemic to Western
Australia, and the floral emblem of that state.
</item 7>

<item 8>
The entries describe sports teams, venues, parks, and communities: Seattle Sounders FC 2, a Sounders reserve team founded in 2014; Charlotte Hornets; London
Skolars; Sacramento Republic FC, 2014 USL champions seeking MLS expansion; and several baseball, racing, and pipe-band organizations. Facilities include
Boston’s TD Garden, Braves Field site, and Camden Yards complex; BYU’s Smith Fieldhouse; Campeche’s Estadio Nelson Barrera; and Sacramento’s Papa
</item 8>

<item 9>
Sønner av Norge
Sønner av Norge (originally "Sønner af Norge", literally "Sons of Norway") is the common title of the anthem Norsk Nationalsang (literally, "Norwegian National
Anthem"), which was the "de facto" national anthem of Norway from 1820 until the early 20th century.

 From the mid-1860s, "Ja, vi elsker dette landet" gradually came to occupy the unofficial position as national anthem, but was used alongside "Sønner af Norge"
until the early 20th century, with "Sønner af Norge" being preferred in official situations.
</item 9>

<item 10>
Green Bay Phoenix men's soccer
The Green Bay Phoenix men's soccer team is a National Collegiate Athletic Association Division I college soccer team composed of student-athletes attending the
University of Wisconsin–Green Bay.

 The Phoenix play their home matches at Aldo Santaga Stadium.

 Like most of the other Green Bay Phoenix athletic teams, the men's soccer team competes in the Horizon League of the National Collegiate Athletic Association.
</item 10>

<item 11>
2001 Goodwill Games
The 2001 Goodwill Games was the fifth and final edition of the international multi-sport event.

 The competition was held in Brisbane, Queensland, Australia from 29 August to 9 September 2001.

 A total around 1300 athletes took part in 14 sporting competitions.
</item 11>

<item 12>
Australia (Gyroscope song)
"Australia" is a song by Australian rock band Gyroscope, from the album "Breed Obsession".

 It was released as the third single from their highly successful album, which peaked at number one on the Australian Albums Chart.

 The song was released to radio in May 2008, and was released as a CD single and digital download on 14 June 2008, along with two acoustic pieces.

 One of those being a live acoustic version of "Australia", the other a live acoustic cover of Chris Isaak's "Wicked Game".
</item 12>

<item 13>
Spencer Park, Queensland
Spencer Park (currently known as Corporate Travel Management Stadium) is a football stadium located in the suburb of Newmarket, north of Brisbane, Queensland,
Australia.

 It is home to National Premier Leagues Queensland team Brisbane City FC.

 The stadium, while officially holding 10,000, seats only 3,000 under the grandstand, the "Gino Merlo Stand".

 The stadium opened in 1963 on the site of an old Brisbane City Council waste disposal site, and underwent a major renovation in 1981 with the construction of
the Gino Merlo Stand.

 The stadium is home to La Rustica restaurant, where traditional Italian foods, including pizza, are served.
</item 13>

<item 14>
Vanuatu national under-23 football team
The Vanuatu national under-23 football team, also known as Vanuatu Cyclone, represents Vanuatu at U23 tournaments.

 The team is considered to be the feeder team for the Vanuatu national football team.

 They are controlled by the Vanuatu Football Federation.

 The team has gained notoriety for thrashing Micronesia's side 46–0 in the 2015 Pacific Games.
</item 14>

<item 15>
Australia at the 2015 Pacific Games
Australia competed at the 2015 Pacific Games in Port Moresby, Papua New Guinea from 4 to 18 July 2015.

 Australia qualified 43 athletes.

 It was the first time that Australia has competed in the Pacific Games.
</item 15>

<item 16>
Anigozanthos
Anigozanthos is a small genus of Australian plants in the Bloodwort family Haemodoraceae.

 The 11 species and several subspecies are commonly known as kangaroo paw and catspaw depending on the shape of their flowers.

 A further species, previously identified as "Anigozanthos fuliginosus" and commonly known as the black kangaroo paw, has been transferred to its own monotypic
genus and is now known as "Macropidia fuliginosa".
</item 16>

<item 17>
Waltzing Matilda
"Waltzing Matilda" is Australia's best-known bush ballad, and has been described as the country's "unofficial national anthem".
</item 17>

<item 18>
Anigozanthos flavidus
Anigozanthos flavidus is a species of plant found in Southwest Australia.

 It is member of the Haemodoraceae family.

 It is commonly known as the tall, yellow, or evergreen, kangaroo paw.

 The specific epithet, "flavidus", refers to the yellow flowers of this plant.
</item 18>

<item 19>
Alpine National Park (Victoria): 646,000 ha, Australia’s largest; includes Mount Bogong (1,986 m), borders Kosciuszko NP, and joined the Australian National
Heritage List in 2008. Tweed Volcano: 23-million-year-old NSW shield volcano; erosion formed the Southern Hemisphere’s largest caldera. Barry Way: remote 170-km
alpine route from Jindabyne to Buchan, partly unsealed and seasonally hazardous. Broken Hill
</item 19>

<item 20>
Australia women's national soccer team
The Australian women's national soccer team represents Australia in international women's soccer at the senior level.

 The team is overseen by the governing body for soccer in Australia, Football Federation Australia (FFA), which is currently a member of the Asian Football
Confederation (AFC) and the regional ASEAN Football Federation (AFF) since leaving the Oceania Football Confederation (OFC) in 2006.

 The team's official nickname is the Matildas (from the Australian folk song "Waltzing Matilda"), having been known as the Female Socceroos before 1995.

 The current team manager is Alen Stajcic.
</item 20>
=== END ITEM id=fecc2f761364ad9c ===

=== ITEM id=20297958d7b574fa ===
Gold sentences and facts:
Sentence 0: A justice of the peace ( JP ) is a judicial officer , of a lower or puisne court , elected or appointed by means of a commission ( letters patent ) to keep the peace . In past centuries the term commissioner of the peace was often used with the same meaning . Depending on the jurisdiction , such justices dispense summary justice or merely deal with local administrative applications in common law jurisdictions . Justices of the peace are appointed or elected from the citizens of the jurisdiction in which they serve , and are ( or were ) usually not required to have any formal legal education in order to qualify for the office . Some jurisdictions have varying forms of training for JPs .
  Fact 0.0: A justice of the peace (JP) is a judicial officer.
  Fact 0.1: A justice of the peace is a judicial officer of a lower or puisne court.
  Fact 0.2: A justice of the peace is elected or appointed by means of a commission (letters patent).
  Fact 0.3: A justice of the peace is elected or appointed to keep the peace.
  Fact 0.4: In past centuries the term commissioner of the peace was often used with the same meaning as justice of the peace.
  Fact 0.5: Depending on the jurisdiction, justices of the peace dispense summary justice.
  Fact 0.6: Depending on the jurisdiction, justices of the peace merely deal with local administrative applications in common law jurisdictions.
  Fact 0.7: Justices of the peace are appointed or elected from the citizens of the jurisdiction in which they serve.
  Fact 0.8: Justices of the peace are (or were) usually not required to have any formal legal education in order to qualify for the office.
  Fact 0.9: Some jurisdictions have varying forms of training for justices of the peace.

Retrieved items:
<item 1>
Justice of the peace
Additionally , the Justice Court hears cases involving county ordinances ( ordinances enacted by the board of supervisors that apply only to unincorporated
areas ) , civil lawsuits up to a limit of $10,000 , small claims cases up to $2,500 , and issues evictions , called writs of restitution ( after a forcible
detainer or special detainer action ( eviction ) being successfully completed by a landlord ) . Justices of the peace , also called JPs , or Judges of the
Justice Court , are elected in partisan elections for four - year terms from specific districts called precincts . They have the same authority and
responsibility as all other judges in the state with respect to performing marriages , administrating oaths , adhering to the code of judicial conduct , and all
aspects of justice administration . However , Arizona law does not require justices of the peace to be lawyers . Many justices of the peace are not legally
trained , although all are required by the Arizona Supreme Court to complete a course at the Arizona Judicial College . As with JPs , municipal judges in
Arizona are not required to be lawyers . Arkansas ( edit ) This section does not cite any sources .
</item 1>

<item 2>
Justice of the peace
These courts were introduced in 2009 as a replacement for the district courts ( established in 1975 ) , which in turn replaced burgh police courts . Justices
sit alone or in threes with a qualified legal assessor as convener or clerk of court . They handle many cases of breaches of the peace , drunkenness , minor
assaults , petty theft , and offences under the Civic Government ( Scotland ) Act 1982 . The maximum sentencing power of a justice of the peace is 60 days
imprisonment , or a fine up to £ 2,500 , or both , and the ability to disqualify drivers . In 2006 , the Scottish Government announced its intention to unify
the management of the sheriff and district courts in Scotland , but retaining lay justices , as part of its initiative to create a unified judiciary under the
Lord President . Following the passage of the Criminal Proceedings etc . ( Reform ) ( Scotland ) Act 2007 the justice of the peace courts were implemented on a
sheriffdom - by - sheriffdom basis . In Glasgow , the volume of business required the employment of three solicitors as `` stipendiary magistrates '' who sat in
place of the lay justices .
</item 2>

<item 3>
In the United States, justices of the peace are officials with limited judicial or magisterial powers. They commonly handle misdemeanors, traffic offenses,
small claims, landlord–tenant disputes, and civil marriages; proceedings are often faster and less formal, and some cases may receive a new trial in a higher
court. In Arizona, elected JPs serve four-year terms by precinct and hear traffic, misdemeanor, restraining-order, county-ordinance, civil claims up to $10,000,
small claims up
</item 3>

<item 4>
Justice of the peace
Candidates must successfully complete a three - day training course run by the Department of Justice . Bail justices , who are also volunteers , also have some
limited powers under federal legislation , including the power to conduct interstate extradition hearings and extending question time for federal police . Bail
Justices may use the post-nominals BJ after their names . New South Wales ( edit ) The most common functions performed by a justice of the peace in New South
Wales are to witness the signing of a statutory declaration , witness the signing of an affidavit and certify that a copy of an original document is a true copy
. JPs are appointed by the Governor of New South Wales for five - year terms . They are volunteers , who come from all walks of life and all sections of the
community . JPs are people who are trusted to be honest , careful and impartial when performing the functions of a JP . They must not charge a fee or accept a
gift for providing JP services , tell people what to write in a statutory declaration or affidavit or write it for them or give them legal advice . Ways to find
a JP in New South Wales include : 1 . Search the JP Public Register .
</item 4>

<item 5>
Justice of the peace
Justices of the peace are elected every two years to these partisan offices . Massachusetts , Connecticut , Vermont ( edit ) Justices of the peace in the
Commonwealth of Massachusetts are often called on to perform marriages and , especially same - sex marriages , which certain religious officials are not willing
to oversee . Justices of the peace in Connecticut can preside over same - sex marriages . Unlike Massachusetts , Connecticut JPs are not penalized for refusing
to perform such ceremonies . Justices of the peace in Connecticut , Massachusetts , and Vermont have the same general oath - giving powers as a notary public .
Louisiana Are elected to serve six year terms as the judicial authority of a ward or district . Have jurisdiction in civil matters when the amount in dispute
does not exceed $5,000 . Do not have jurisdiction when a title to real estate is involved , when the state or any political subdivision is a defendant , or in
successions or probate matters . Can perform marriage ceremonies Minnesota ( edit ) In Minnesota , the history of justices of the peace dates back hundreds of
years to a time when they were considered to be some of the most powerful officials in terms of the authority that they had to influence change in a community .
</item 5>

<item 6>
Justice of the peace
Similar matters in some places outside New York are handled by a justice of the peace . New Hampshire ( edit ) New Hampshire justices of the peace are
commissioned magisterial officers , appointed by the Governor and Executive Council to terms of five years , with the power to administer oaths , acknowledge
instruments , perform marriage ceremonies and , effective January 1 , 2008 , solemnize civil unions for same - sex couples . They may also order compulsory
mental examinations for good cause , act as a magisterial official regarding enforcement complaints on orders for isolation or quarantine issued by the
Commissioner of Health and Human Services , administer oaths of office to public officials , take depositions and issue subpoenas . New Hampshire justices of
the peace are also authorized , upon a showing of probable cause supported by affidavit , to issue arrest warrants , search warrants , administrative inspection
warrants and by court appointment , to fix and receive bail in criminal cases . Texas ( edit ) In Texas , JP 's are elected on a partisan ballot every four
years . Texas does not require a JP to be an attorney in good standing . However , JP 's are required to be `` well versed in the law '' and take mandatory
classes to retain their office .
</item 6>

<item 7>
The office of justice of the peace originated in England as a role for maintaining public order. In 1195, Richard I and Hubert Walter appointed knights to
preserve the King’s peace; a 1327 act called for county officials to “guard the peace.” The title “justice of the peace” dates to 1361, under Edward III, and
reflects the Crown’s duty to maintain the sovereign’s peace. Related topics include magistrates, notaries, and courts.
</item 7>

<item 8>
Justice of the peace
Administrative justice of the peace are court officers appointed by the Minister of Justice , and perform duties such as receiving criminal informations and
issuing warrants . Presiding justice of the peace are appointed by commission under the Great Seal , and can try some criminal matters and issue warrants . They
are appointed from advocates of at least ten years ' standing and serve full - time until the age of 70 . Yukon ( edit ) In Yukon , justices of the peace are
lay officers of the court . They sit in the Justice of the Peace Court , which is part of the Territorial Court of Yukon . Hong Kong ( edit ) In Hong Kong , the
historical functions of justices of the peace have been replaced by full - time , legally qualified magistrates . Nowadays , justices of the peace are
essentially titles of honour given by the Government to community leaders , and to certain officials while they are in their terms of offices . They have no
judicial functions , and their main duties include visiting prisons , institutions for young offenders and drug addicts , psychiatric hospitals , remand homes ,
places of refuge , reception and detention centres , administering statutory declarations , and serving as members of advisory panels .
</item 8>

<item 9>
Justice of the peace
United states ( edit ) In some US states , the justice of the peace is a judge of a court of limited jurisdiction , a magistrate , or a quasi-judicial official
with certain statutory or common law magisterial powers . Some states have special qualifications or unique features for the office . The justice of the peace
typically presides over a court that hears misdemeanor cases , traffic violations , and other petty criminal infractions . The justice of the peace may also
have authority over cases involving small debts , landlord and tenant disputes , or other small claims court proceedings . Proceedings before justices of the
peace are often faster and less formal than the proceedings in other courts . In some jurisdictions a party convicted or found liable before a justice of the
peace may have the right to a trial de novo before the judge of a higher court rather than an appeal strictly considered . A justice of the peace also performs
civil marriages . Arizona ( edit ) A justice of the peace has the same jurisdiction as a municipal magistrate with respect to traffic and misdemeanor cases and
restraining orders , though over cases whose affairs are not contained within the confines of a single municipality .
</item 9>

<item 10>
Justice of the peace
Their judicial powers were replaced by full - time , legally qualified district justices ( now called district judges ) and their quasi-judicial powers by lay
Peace Commissioners . Peace commissioners may sign statutory declarations , and may issue summons and search warrants to the Garda Síochána ( Irish police ) . A
Peace Commissioner can not sign an Affidavit , in Ireland that function is performed by a Commissioner for Oaths . Jamaica ( edit ) A justice of the peace ( JP
) , according to the Ministry of Justice , is a person of unquestionable integrity who seeks to promote and protect the rights of the individual and helps to
provide justice to persons in a particular community . Additionally , the JP serves as a justice in petty court sessions , attends juvenile court sessions ,
issues summonses , considers applications for bail , explains and signs legal documents , sits on licensing panels , and gives counsel / advice . Any Jamaican
citizen that can speak and write English is eligible to become a JP . Any club / organisation / citizen can recommend someone to become JP for a community . JPs
are chosen under the Governor - General 's discretion .
</item 10>

<item 11>
Justice of the peace
JPs are chosen under the Governor - General 's discretion . Malaysia ( edit ) In Malaysia , justices of the peace have largely been replaced in magistrates '
courts by legally qualified ( first - class ) stipendiary magistrates . However , state governments continue to appoint justices of the peace as honours . In
2004 , some associations of justices of the peace pressed the federal government to allow justices of the peace to sit as second - class magistrates in order to
reduce the backlog of cases in the courts . New Zealand ( edit ) A Justice of the Peace in New Zealand is someone of good stature in the community who is
authorized to witness and sign statutory declarations and affidavits as well as certify documents . They may also perform citizenship ceremonies and act as a
Visiting Justice in prisons the function of which is to record a prisoner 's grievance and decide on its validity . They have certain powers to issue search
warrants , and ( in conjunction with another justice of the peace ) may try minor criminal trials in the district court and exercise powers to remand defendants
in custody , grant bail , and adjourn court hearings .
</item 11>

<item 12>
Justice of the peace
( PLD 2016 Supreme Court 581 ) It is pertinent to note however , as many academics have pointed out , that there is great utility in the appointment of such
justices especially in rural areas where enmity between rival groups can lead to the inability of registration of cognizable offences and biased judicial
proceedings . Singapore ( edit ) A justice of the peace in Singapore derives his powers from statute law . He is appointed by the President of the Republic of
Singapore , under the provisions of section 11 ( l ) of the Subordinate Courts Act ( Cap. 321 ) . The President may revoke the appointment of any justice of the
peace . A newly appointed justice of the peace is required by section 17 of the Subordinate Courts Act , to take the oath of office and allegiance as set out in
the schedule to the Subordinate Courts Act , before exercising the functions of his office . In their role , JPs serve as visiting justices of Singapore prisons
, mediators or referees in the subordinate courts . They may also solemnise marriages in the Registry of Marriages or perform the duties of the magistrate
conferred on them by any written law .
</item 12>

<item 13>
Justice of the peace
A JP has contempt power of $100 and up to 3 days in jail per occurrence . A JP is also authorized to perform marriage ceremonies . Replacement with other courts
( edit ) In many states , the office of justice of the peace has been abolished or transferred to another court , such as the magistrate court . In larger
cities , cases may be heard in a municipal court which has jurisdiction only within that city . Most efforts to abolish the office of justice of the peace have
been led by the American Bar Association , which views non-lawyer judges as no longer necessary , as there are now far more persons with formal legal education
than in the past when justices of the peace were first used . California formerly had justice of the peace courts staffed by lay judges , but began phasing them
out after a landmark 1974 decision in which the Supreme Court of California unanimously held that it was a violation of federal due process ( under the
Fourteenth Amendment to the U.S. Constitution ) to allow a non-lawyer to preside over a criminal trial which could result in incarceration of the defendant .
</item 13>

<item 14>
In New Hampshire, justices of the peace are appointed by the Governor and Executive Council for five-year terms. Their duties include administering oaths,
acknowledging documents, performing marriages, and exercising certain judicial powers, such as issuing warrants and subpoenas, ordering mental examinations, and
setting bail when appointed by a court. In Texas, JPs are elected on partisan ballots every four years; they need not be attorneys but must be well versed in
the law and complete mandatory training to remain in office.
</item 14>

<item 15>
A justice of the peace (JP) is a lower-court judicial officer appointed or elected to maintain the peace. Depending on the jurisdiction, JPs handle summary
justice or local administrative matters. They are generally drawn from local citizens and often do not need formal legal education, though some jurisdictions
provide training. Historically, “commissioner of the peace” was a similar title.
</item 15>

<item 16>
Justice of the peace
This was the case in the Tati Concessions Land , a gold - mining concession ( territory ) in the Matabele kingdom , until its annexation by the British
Bechuanaland protectorate . See also : Magistrates ' court ( Russia ) Modern use ( edit ) Australia ( edit ) A justice of the peace in Australia is typically
someone of good stature in the community who is authorised to witness and sign statutory declarations and affidavits and to certify copies of original documents
. Criteria for appointment vary widely , depending on the state . Queensland ( edit ) In the state of Queensland , a `` justice of the peace ( qualified ) ''
has the additional powers to issue search warrants and arrest warrants and , in conjunction with another justice of the peace ( qualified ) constitute a
magistrates ' court for exercising powers to remand defendants in custody , grant bail , and adjourn court hearings . Some justices are appointed as justice of
the peace ( magistrates ' court ) , usually in remote aboriginal communities , to perform many of the functions that might otherwise fall to a stipendiary
magistrate .
</item 16>

<item 17>
Justices of the peace (JPs) originated in England to preserve the King’s peace; the title dates to 1361. Their roles vary widely: they may hear minor criminal
or civil cases, issue warrants, set bail, conduct inquests, administer oaths, witness documents, or perform marriages. Some are trained lawyers; many are lay or
volunteer officials. U.S. powers and election or appointment rules differ by state. In Britain, lay magistrates handle most summary offences; Scotland’s
</item 17>

<item 18>
Justice of the peace
Justice of the peace - wikipedia Justice of the peace Jump to : navigation , search This article needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2017 ) ( Learn how and when to
remove this template message ) Taos County , New Mexico . Justice of the Peace Montoyo hears a minor case . ( 1941 ) A justice of the peace ( JP ) is a judicial
officer , of a lower or puisne court , elected or appointed by means of a commission ( letters patent ) to keep the peace . In past centuries the term
commissioner of the peace was often used with the same meaning . Depending on the jurisdiction , such justices dispense summary justice or merely deal with
local administrative applications in common law jurisdictions . Justices of the peace are appointed or elected from the citizens of the jurisdiction in which
they serve , and are ( or were ) usually not required to have any formal legal education in order to qualify for the office . Some jurisdictions have varying
forms of training for JPs . Contents ( hide ) 1 History 2 Modern use 2.1 Australia 2.1.
</item 18>

<item 19>
Justice of the peace
Belgium ( edit ) In Belgium , the justice of the peace ( French : juge de paix , Dutch : vrederechter ) is a law - trained judge who sits the lowest Court of
record with original jurisdiction over small claims ( less than € 2500 ) matters of civil , commercial , and family law , including : tenancy and lease disputes
, neighborhood disputes ( party structures , trespassing , noise pollution ) , apartment buildings , small deceased estates , alimony , guardianships & adoption
, and the commitment of mental patients and oversight of their care . Litigants may opt either for conciliation or trial . Lawyers may act as locum tenens JPs .
Canada ( edit ) In Canada , justices of the peace play a role in the administration of justice at the provincial level . Justices are generally appointed by the
lieutenant governors of Canada 's provinces , and by the commissioners of Canada 's territories , on the advice of their relevant premier or Attorney General .
</item 19>

<item 20>
Justice of the peace
JPs , who are also volunteers , are selected through an extensive interview , written exam and practical testing . They are recommended by the state attorney -
general and appointed by the governor - in - council , and it is their job to authorise and witness statutory declarations and affidavits within the state of
Victoria . There are currently around 4,800 JPs serving in all areas of the state . Bail justices ( edit ) The role of a bail justice is to hear bail
applications ( under the Bail Act 1977 ) and to hear applications for interim accommodation orders for children ( under the Children and Young Persons Act 1989
) within Victoria . Bail justices , once appointed , may remain in their role until they turn 70 years of age ( although they must be under 65 at the time of
their appointment ) . They are often required to attend call outs and rule on bail applications or protection applications for children in danger on weekends
and late at night when the courts are closed , but they can also witness Victorian statutory declarations and affidavits . Candidates must successfully complete
a three - day training course run by the Department of Justice .
</item 20>
=== END ITEM id=20297958d7b574fa ===
