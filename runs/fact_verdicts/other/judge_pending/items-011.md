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

=== ITEM id=0f5fc100e8c2926d ===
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
The average cost method relies on average unit cost to calculate cost of units sold and ending inventory . Several variations on the calculation may be used ,
including weighted average and moving average . First - In First - Out ( FIFO ) assumes that the items purchased or produced first are sold first . Costs of
inventory per unit or item are determined at the time made or acquired . The oldest cost ( i.e. , the first in ) is then matched against revenue and assigned to
cost of goods sold . Last - In First - Out ( LIFO ) is the reverse of FIFO . Some systems permit determining the costs of goods at the time acquired or made ,
but assigning costs to goods sold under the assumption that the goods made or acquired last are sold first . Costs of specific goods acquired or made are added
to a pool of costs for the type of goods . Under this system , the business may maintain costs under FIFO but track an offset in the form of a LIFO reserve .
Such reserve ( an asset or contra - asset ) represents the difference in cost of inventory under the FIFO and LIFO assumptions . Such amount may be different
for financial reporting and tax purposes in the United States .
</item 1>

<item 2>
Cost of goods sold
LIFO FIFO Avg . LIFO 40 20 22 24 20 18 16 45 32 31 30 13 14 15 38 32 31 30 6 7 8 Total 123 84 84 84 39 39 39 Write - downs and allowances ( edit ) The value of
goods held for sale by a business may decline due to a number of factors . The goods may prove to be defective or below normal quality standards ( subnormal ) .
The goods may become obsolete . The market value of the goods may simply decline due to economic factors . Where the market value of goods has declined for
whatever reasons , the business may choose to value its inventory at the lower of cost or market value , also known as net realizable value . This may be
recorded by accruing an expense ( i.e. , creating an inventory reserve ) for declines due to obsolescence , etc . Current period net income as well as net
inventory value at the end of the period is reduced for the decline in value . Any property held by a business may decline in value or be damaged by unusual
events , such as a fire .
</item 2>

<item 3>
Cost of goods sold
U.S. Internal Revenue Service Publication 334 , Tax Guide for Small Business , pages 27 -- 29 . U.S. Financial Accounting Standards Board ASC 330 . ( hide )
Accounting Type Financial accounting Cost accounting Statements Balance sheet Income statement Cash flow statement Terms Revenue Cost of goods sold Operating
expenses Capital expenditure Depreciation Gross profit Net profit Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Cost_of_goods_sold&oldid=834402233 '' Categories : Inventory Accounting terminology Costs Sales Hidden categories :
All articles with dead external links Articles with dead external links from April 2018 Webarchive template wayback links Talk Contents About Wikipedia Deutsch
فارسی Bahasa Indonesia עברית Lietuvių 日本 語 Polski Русский Українська 中文 3 more Edit links This page was last edited on 5 April 2018 , at 14 : 57 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 3>

<item 4>
Cost of goods sold
Costs are associated with particular goods using one of the several formulas , including specific identification , first - in first - out ( FIFO ) , or average
cost . Costs include all costs of purchase , costs of conversion and other costs that are incurred in bringing the inventories to their present location and
condition . Costs of goods made by the businesses include material , labor , and allocated overhead . The costs of those goods which are not yet sold are
deferred as costs of inventory until the inventory is sold or written down in value . Contents ( hide ) 1 Overview 2 Importance of inventories 3 Cost of goods
for resale 4 Cost of goods made by the business 5 Identification conventions 6 Example 7 Write - downs and allowances 8 Alternative views 9 Other terms 10 See
also 11 References 12 Further reading 12.1 Formal guidance Overview ( edit ) Many businesses sell goods that they have bought or produced . When the goods are
bought or produced , the costs associated with such goods are capitalized as part of inventory ( or stock ) of goods . These costs are treated as an expense in
the period the business recognizes income from sale of the goods .
</item 4>

<item 5>
Cost of goods sold
Jump up ^ 26 USC 263A , 26 CFR 1.263 A-3 ( c ) Archived 2011 - 06 - 12 at the Wayback Machine ... Jump up ^ Presti & Naegele Newsletter FAQ : What is `` cost of
goods sold '' ? Jump up ^ IAS 2 , paragraph 11 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraphs 12 - 14 ; 26 USC 263A ( a ) ( 2 ) ... Jump up ^ ASC 330 -
10 - 30 - 10 . Jump up ^ ASC 330 - 10 - 30 - 9 . Jump up ^ IAS 2 , paragraph 24 . Jump up ^ ASC 330 - 10 - 35 ; IAS 2 , paragraphs 28 - 33 . Further reading (
edit ) Fox , Stephen C , Income Tax in the USA chapter 23 , 2013 edition ISBN 978 - 0 - 9851 - 8233 - 5 , ASIN B00BCSNOGG .
</item 5>

<item 6>
Cost of goods sold
Most businesses make more than one of a particular item . Thus , costs are incurred for multiple items rather than a particular item sold . Determining how much
of each of these components to allocate to particular goods requires either tracking the particular costs or making some allocations of costs . Parts and raw
materials are often tracked to particular sets ( e.g. , batches or production runs ) of goods , then allocated to each item . Labor costs include direct labor
and indirect labor . Direct labor costs are the wages paid to those employees who spend all their time working directly on the product being manufactured .
Indirect labor costs are the wages paid to other factory employees involved in production . Costs of payroll taxes and fringe benefits are generally included in
labor costs , but may be treated as overhead costs . Labor costs may be allocated to an item or set of items based on timekeeping records . Costs of materials
include direct raw materials , as well as supplies and indirect materials . Where non-incidental amounts of supplies are maintained , the taxpayer must keep
inventories of the supplies for income tax purposes , charging them to expense or cost of goods sold as used rather than as purchased .
</item 6>

<item 7>
Cost of goods sold
Her cost of goods sold depends on her inventory method . Under specific identification , the cost of goods sold is 10 + 12 , the particular costs of machines A
and C. If she uses FIFO , her costs are 20 ( 10 + 10 ) . If she uses average cost , her costs are 22 ( ( 10 + 10 + 12 + 12 ) / 4 x 2 ) . If she uses LIFO , her
costs are 24 ( 12 + 12 ) . Thus , her profit for accounting and tax purposes may be 20 , 18 , or 16 , depending on her inventory method . After the sales , her
inventory values are either 20 , 22 or 24 . After year end , Jane decides she can make more money by improving machines B and D. She buys and uses 10 of parts
and supplies , and it takes 6 hours at 2 per hour to make the improvements to each machine . Jane has overhead , including rent and electricity . She calculates
that the overhead adds 0.5 per hour to her costs .
</item 7>

<item 8>
Cost of goods sold
Other methods may be used to associate overhead costs with particular goods produced . Overhead rates may be standard rates , in which case there may be
variances , or may be adjusted for each set of goods produced . Identification conventions ( edit ) In some cases , the cost of goods sold may be identified
with the item sold . Ordinarily , however , the identity of goods is lost between the time of purchase or manufacture and the time of sale . Determining which
goods have been sold , and the cost of those goods , requires either identifying the goods or using a convention to assume which goods were sold . This may be
referred to as a cost flow assumption or inventory identification assumption or convention . The following methods are available in many jurisdictions for
associating costs with goods sold and goods still on hand : Specific identification . Under this method , particular items are identified , and costs are
tracked with respect to each item . This may require considerable recordkeeping . This method can not be used where the goods or items are indistinguishable or
fungible . Average cost . The average cost method relies on average unit cost to calculate cost of units sold and ending inventory .
</item 8>

<item 9>
Cost of goods sold
Cost of goods sold may be the same or different for accounting and tax purposes , depending on the rules of the particular jurisdiction . Certain expenses are
included in COGS . Expenses that are included in COGS can not be deducted again as a business expense . COGS expenses include : The cost of products or raw
materials , including freight or shipping charges ; The cost of storing products the business sells ; Direct labor costs for workers who produce the products ;
and Factory overhead expenses . Depreciation Importance of inventories ( edit ) Inventories have a significant effect on profits . A business that makes or buys
goods to sell must keep track of inventories of goods under all accounting and income tax rules . An example illustrates why . Fred buys auto parts and resells
them . In 2008 , Fred buys $100 worth of parts . He sells parts for $80 that he bought for $30 , and has $70 worth of parts left . In 2009 , he sells the
remainder of the parts for $180 . If he keeps track of inventory , his profit in 2008 is $50 , and his profit in 2009 is $110 , or $160 in total .
</item 9>

<item 10>
Cost of goods sold
She calculates that the overhead adds 0.5 per hour to her costs . Thus , Jane has spent 20 to improve each machine ( 10 / 2 + 12 + ( 6 x 0.5 ) ) . She sells
machine D for 45 . Her cost for that machine depends on her inventory method . If she used FIFO , the cost of machine D is 12 plus 20 she spent improving it ,
for a profit of 13 . Remember , she used up the two 10 cost items already under FIFO . If she uses average cost , it is 11 plus 20 , for a profit of 14 . If she
used LIFO , the cost would be 10 plus 20 for a profit of 15 . In year 3 , Jane sells the last machine for 38 and quits the business . She recovers the last of
her costs . Her total profits for the three years are the same under all inventory methods . Only the timing of income and the balance of inventory differ .
Here is a comparison under FIFO , Average Cost , and LIFO : Cost of Goods Sold -- -- -- Profit -- -- -- Year Sales FIFO Avg .
</item 10>

<item 11>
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
</item 11>

<item 12>
Cost of goods sold
If he deducted all the costs in 2008 , he would have a loss of $20 in 2008 and a profit of $180 in 2009 . The total is the same , but the timing is much
different . Most countries ' accounting and income tax rules ( if the country has an income tax ) require the use of inventories for all businesses that
regularly sell goods they have made or bought . Cost of goods for resale ( edit ) Cost of goods purchased for resale includes purchase price as well as all
other costs of acquisitions , excluding any discounts . Additional costs may include freight paid to acquire the goods , customs duties , sales or use taxes not
recoverable paid on materials used , and fees paid for acquisition . For financial reporting purposes such period costs as purchasing department , warehouse ,
and other operating expenses are usually not treated as part of inventory or cost of goods sold . For U.S. income tax purposes , some of these period costs must
be capitalized as part of inventory . Costs of selling , packing , and shipping goods to customers are treated as operating expenses related to the sale . Both
International and U.S.
</item 12>

<item 13>
Cost of goods sold
Other terms ( edit ) Net sales = gross sales -- ( customer discounts , returns , and allowances ) Gross profit = net sales -- cost of goods sold Operating
profit = gross profit -- total operating expenses Net profit = operating profit -- taxes -- interest Net profit = net sales -- cost of goods sold -- operating
expense -- taxes -- interest See also ( edit ) Cost of Revenue Inventory Average cost method List of business and finance abbreviations Accounting standards
Income tax in the USA References ( edit ) Jump up ^ U.S. Financial Accounting Standards Board ( FASB ) Accounting Standards Codification ASC 330 - 10 - 30 - 1 ;
International Accounting Standards IAS 2 , paragraph 10 . Jump up ^ IAS 2 , paragraph 34 . Jump up ^ This includes manufacturing from parts or raw materials .
Jump up ^ ASC 330 - 10 - 30 - 2 . Jump up ^ ASC 330 - 10 - 30 - 1 ; IAS 2 , paragraph 11 .
</item 13>

<item 14>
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
</item 14>

<item 15>
Cost of goods sold
Determining costs requires keeping records of goods or materials purchased and any discounts on such purchase . In addition , if the goods are modified , the
business must determine the costs incurred in modifying the goods . Such modification costs include labor , supplies or additional material , supervision ,
quality control and use of equipment . Principles for determining costs may be easily stated , but application in practice is often difficult due to a variety
of considerations in the allocation of costs . Cost of goods sold may also reflect adjustments . Among the potential adjustments are decline in value of the
goods ( i.e. , lower market value than cost ) , obsolescence , damage , etc . When multiple goods are bought or made , it may be necessary to identify which
costs relate to which particular goods sold . This may be done using an identification convention , such as specific identification of the goods , first - in -
first - out ( FIFO ) , or average cost . Alternative systems may be used in some countries , such as last - in - first - out ( LIFO ) , gross profit method ,
retail method , or combinations of these .
</item 15>

<item 16>
Cost of goods sold
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 16>

<item 17>
Cost of goods sold
The loss of value where the goods are destroyed is accounted for as a loss , and the inventory is fully written off . Generally , such loss is recognized for
both financial reporting and tax purposes . However , book and tax amounts may differ under some systems . Alternative views ( edit ) Alternatives to
traditional cost accounting have been proposed by various management theorists . These include : Throughput Accounting , under the Theory of Constraints , under
which only Totally variable costs are included in cost of goods sold and inventory is treated as investment . Lean accounting , in which most traditional
costing methods are ignored in favor of measuring weekly `` value streams '' . Resource consumption accounting , which discards most current accounting concepts
in favor of proportional costing based on simulations . None of these views conform to U.S. Generally Accepted Accounting Principles or International Accounting
Standards , nor are any accepted for most income or other tax reporting purposes .
</item 17>

<item 18>
Cost of goods sold
Such amount may be different for financial reporting and tax purposes in the United States . Dollar Value LIFO . Under this variation of LIFO , increases or
decreases in the LIFO reserve are determined based on dollar values rather than quantities . Retail inventory method . Resellers of goods may use this method to
simplify recordkeeping . The calculated cost of goods on hand at the end of a period is the ratio of cost of goods acquired to the retail value of the goods
times the retail value of goods on hand . Cost of goods acquired includes beginning inventory as previously valued plus purchases . Cost of goods sold is then
beginning inventory plus purchases less the calculated cost of goods on hand at the end of the period . Example ( edit ) Jane owns a business that resells
machines . At the start of 2009 , she has no machines or parts on hand . She buys machines A and B for 10 each , and later buys machines C and D for 12 each .
All the machines are the same , but they have serial numbers . Jane sells machines A and C for 20 each . Her cost of goods sold depends on her inventory method
.
</item 18>

<item 19>
Cost of goods sold
Horngren , Charles T. , et al. : Cost Accounting : A Managerial Emphasis ISBN 978 - 0 - 1329 - 6064 - 9 ASIN B00B6F3AWI . Kieso , Donald E ; Weygandt , Jerry J.
; and Warfield , Terry D. : Intermediate Accounting , Chapters 8 and 9 . ISBN 978 - 0 - 4705 - 8723 - 2 ASIN B006PKWD8G . Kinney , Michael R. : Cost Accounting
: Foundations and Evolutions . ISBN 978 - 1 - 1119 - 7172 - 4 . Lanen , William , et al. : `` Fundamentals of Cost Accounting . ISBN 978 - 0 - 0735 - 2711 - 6
ASIN B005MR88U0 . Walter , Larry : Principles of Accounting , Chapter 8 , Inventory . Formal guidance ( edit ) International Accounting Standards IAS 2 ,
Inventories . U.S.
</item 19>

<item 20>
Cost of goods sold
Both International and U.S. accounting standards require that certain abnormal costs , such as those associated with idle capacity , must be treated as expenses
rather than part of inventory . Discounts that must be deducted from the costs of purchased inventory are the following : Trade discounts ( reduction in the
price of goods that a manufacturer or wholesaler provides to a retailer ) - includes a discount that is always allowed , regardless of the time of payment .
Manufacturer 's rebates -- is based on the dealer 's purchases during the year . Cash discounts ( a reduction in the invoice price that the seller provides if
the dealer pays immediately or within a specified time ) -- it may reduce COGS , or it may be treated separately as gross income . Value added tax is generally
not treated as part of cost of goods sold if it may be used as an input credit or otherwise recoverable from the taxing authority . Cost of goods made by the
business ( edit ) The cost of goods produced in the business should include all costs of production . The key components of cost generally include : Parts , raw
materials and supplies used , Labor , including associated costs such as payroll taxes and benefits , and Overhead of the business allocable to production .
</item 20>
=== END ITEM id=0f5fc100e8c2926d ===

=== ITEM id=9b04950dbee6001f ===
Gold sentences and facts:
Sentence 0: Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.
  Fact 0.0: Guitar World is a monthly music magazine.
  Fact 0.1: Guitar World is devoted to guitarists.
  Fact 0.2: Guitar World has been published since July 1980.
Sentence 1: Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.
  Fact 1.0: Golf Digest is a monthly golf magazine.
  Fact 1.1: Golf Digest is published by Condé Nast Publications.
  Fact 1.2: Golf Digest is published in the United States.
Sentence 2:  The magazine started in 1950, and was sold to The New York Times Company in 1969.
  Fact 2.0: The magazine started in 1950.
  Fact 2.1: The magazine was sold to The New York Times Company in 1969.
Sentence 3:  The headquarters of "Golf Digest" is in Des Moines, Iowa.
  Fact 3.0: The headquarters of Golf Digest is in Des Moines, Iowa.

Retrieved items:
<item 1>
El Gráfico
El Gráfico is a classic monthly Argentine sports magazine.

 The magazine was originally published as a weekly newspaper in May 1919, and then turned to a sports magazine exclusively.

 It has been scheduled monthly from 2002.

 "El Gráfico" is one of the most regarded sports magazines not only in Argentina but in Latin America.

 The magazine was nicknamed "La Biblia del deporte" ("The Bible of sports") due to its chronicles, notable journalists and collaborators and its photography.
</item 1>

<item 2>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 2>

<item 3>
Dick Gordon (sports writer)
Charles Richards Gordon, known as Dick "Scoop" Gordon (January 15, 1911 – December 8, 2008), was an American sports journalist whose works were a regular
feature in venerable sports magazines like "The Sporting News", "Sports Illustrated", and "Baseball Digest".

 After earning his nickname "Scoop" in 1930 by reporting for "The Daily Princetonian" that golfing legend Bobby Jones would be retiring from active competition,
Gordon went on to a sports reporting career which ended in 2008.
</item 3>

<item 4>
World Soccer (magazine)
World Soccer is an English language football magazine published by IPC Media.

 The magazine was established in 1960.

 It specialises in the international football scene.

 Its regular contributing writers include Brian Glanville, Sid Lowe and Tim Vickery.

 "World Soccer" is a member of the European Sports Magazines (ESM), an umbrella group of similar magazines printed in other languages.

 Other members include "A Bola", "Don Balón", "Kicker", "La Gazzetta dello Sport" and "Sport Express".

 The members of this group elect a European "Team of the Month" and a European "Team of the Year".
</item 4>

<item 5>
Golf La Moraleja
It has 6,000 shareholder members.

 In 2013 it was voted the best golf course in Spain by Deporte & Business and in 2014, La Moraleja 3 was voted the second best golf course in Spain by the
American magazine Golf Digest.

 The Club has hosted competitions such as the World Cup of Golf, the Spanish Open or the Paddle Tennis World Championship.
</item 5>

<item 6>
Football World
Football World, later renamed "Athletic World", was an American magazine devoted to the coverage of inter-collegiate sports.

 Its masthead described it as "A Magazine With a Mission to Serve the College Man," a publication "devoted to Inter-collegiate Athletics and sports of Amateur
standing only."

 It was founded in 1921 by J. D. Fetzer.

 The name of the magazine was later changed to "Athletic World" as the coverage extended to a broader range of sports, including women's swimming.

 Unlike other sports magazines of the era, which focused on promoting a healthy lifestyle, "Football World/Athletic World" celebrated the entertainment value of
sports with a special emphasis on the personalities of famous athletes.

 The magazine was renamed "Outing" in December 1924, reflecting a change in its focus.
</item 6>

<item 7>
Sheshan Golf Club
Sheshan Golf Club () is the first premier private golf club in Shanghai, China.

 Founded in 2004, the 18 hole golf course plays to a par of 72 and is designed by Nelson and Haworth Design, and spans over 7,266 yards (6,531 meters).

 Every year, the club plays host to the WGC-HSBC Champions, and is currently the only club to host the Championship.

 Sheshan Golf Club was awarded the Best Golf Course in China by "Golf Digest" in 2013 and currently tops of the list of Top Clubs in China by "Golf Magazine".
</item 7>

<item 8>
André Laguerre
Marc André Laguerre (February 21, 1915 – January 18, 1979) was a journalist and magazine editor, best known as the managing editor of "Sports Illustrated" from
1960 to 1974, during which time he oversaw the growth in the magazine from a niche publication to become the industry leader in weekly sports magazines.

 It was under his leadership that the annual "Sports Illustrated Swimsuit Issue" was first published.

 When he retired in 1974, he had been managing editor of the magazine for 704 issues, then a record among magazines published by Time, Inc., SI's parent
company.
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
Adventist World
Adventist World is a monthly international magazine of the Seventh-day Adventist Church published by the Review and Herald Publishing Association.

 Editors are based in Silver Spring, Maryland and Seoul, Korea.
</item 10>

<item 11>
Jim Geraghty
Jim Geraghty is a conservative blogger and regular contributor to "National Review Online" and "National Review".

 In addition to writing columns for "National Review", Geraghty also blogs for National Review Online and is a former reporter for States News Service.
</item 11>

<item 12>
Esquire (magazine)
Esquire is an American men's magazine, published by the Hearst Corporation in the United States.

 Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
</item 12>

<item 13>
VIVmag
VIVmag is one of the earliest exclusively digital, interactive women's lifestyle magazines.

 Launched in 2006 and backed by Canadian industrialist David Harrison Gilmour (the founder of FIJI Water LLC), the bimonthly magazine is distributed by Zinio
Systems, Inc.

 The first issue appeared in January-February 2007.

 There is no print version.

 The paperless title can be viewed in most browsers or downloaded to your computer and read via the Zinio Reader.

 The magazine is based in Thousand Oaks, California.
</item 13>

<item 14>
Guitar World
Guitar World is a monthly music magazine devoted to guitarists, published since July 1980.

 It contains original interviews, album and gear reviews, and guitar and bass tablature of approximately five songs each month.

 The magazine is published 13 times per year (12 monthly issues and a holiday issue).

 Formerly owned by Harris Publications, Future US bought the magazine in 2003.

 In 2012, NewBay Media bought the Music division of Future US.

 The latter company also published a spin-off title, Guitar Legends, each issue of which typically combined past articles from "Guitar World" under a specific
theme.
</item 14>

<item 15>
Girlfriends (magazine)
Girlfriends was a women's magazine that provided critical coverage of culture, entertainment and world events from a lesbian perspective.

 It was founded by Jacob Anderson-Minshall, Diane Anderson-Minshall and Heather Findlay.

 It also offered relationship, health and travel advice.

 Published monthly from San Francisco since 1993, it was distributed nationwide by Disticor.

 It had the same publisher as lesbian erotica magazine "On Our Backs", but distanced itself from its pornographic counterpart by refusing to carry sexual ads.

 "Girlfriends" magazine ceased publication in 2006.
</item 15>

<item 16>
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
</item 16>

<item 17>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 17>

<item 18>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 18>

<item 19>
Ranger Rick
Ranger Rick, originally Ranger Rick's Nature Magazine, is a children’s nature magazine that is published by the United States National Wildlife Federation.

 The magazine offers feature articles and activities for children, ages 7 and up, in order to spark their interest in the outdoors and become more actively
involved in the environment.

 The magazine's primary intention is to instill a passion for nature and promote activity outdoors.

 NWF also publishes two companion magazines, "Ranger Rick Jr.", which is aimed at ages 4–7, and "Ranger Rick Cub", which is aimed at kids 0–4 years old.)
</item 19>

<item 20>
Augusta National Golf Club
Augusta National Golf Club, located in Augusta, Georgia, is one of the most famous golf clubs in the world.

 Founded by Bobby Jones and Clifford Roberts on the site of the former Fruitland (later Fruitlands) Nursery, the course was designed by Jones and Alister
MacKenzie and opened for play in January 1933.

 Since 1934, it has played host to the annual Masters Tournament, one of the four major championships in professional golf, and the only major played each year
at the same course.

 It was the number one ranked course in "Golf Digest"<nowiki>'</nowiki>s 2009 list of America's 100 greatest courses and is currently the number ten ranked
course on "Golfweek Magazine"' s 2011 list of best classic courses in the United States, in terms of course architecture.
</item 20>
=== END ITEM id=9b04950dbee6001f ===

=== ITEM id=652d957af778a547 ===
Gold sentences and facts:
Sentence 0: Reading Full name Reading Football Club Nickname ( s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season
  Fact 0.0: The full name of the club is Reading Football Club.
  Fact 0.1: The club's nickname is The Royals.
  Fact 0.2: Reading was founded in 1871.
  Fact 0.3: Reading was founded 147 years ago.
  Fact 0.4: Reading's ground is Madejski Stadium, with a ground capacity of 24,161.
  Fact 0.5: Reading's owners are Dai Yongge and Dai Xiuli (majority).
  Fact 0.6: Reading's chairman is Sir John Madejski.
  Fact 0.7: Reading's manager is Jaap Stam.
  Fact 0.8: Reading competed in the Championship in the 2016-17 season, finishing 3rd.
  Fact 0.9: Reading's website is listed as the club website.
Sentence 1: Reading Football Club ownership structure : 75 % Owned by Renhe Sports Management Ltd , 100 % owned by Xiu Li Dai and Yongge Dai . 25 % Owned by Narin Niruttinanon
  Fact 1.0: Reading Football Club's ownership structure is 75% owned by Renhe Sports Management Ltd.
  Fact 1.1: Renhe Sports Management Ltd is 100% owned by Xiu Li Dai and Yongge Dai.
  Fact 1.2: 25% of Reading Football Club is owned by Narin Niruttinanon.

Retrieved items:
<item 1>
Reading F.C.
2006 -- 07 LMA Championship Manager of the Year Brian McDermott 2011 -- 12 Affiliated clubs ( edit ) Albion Hurricanes FC ( 2010 -- present ) Boreham Wood (
2012 -- present ) Charlotte United FC ( 2007 -- present ) Ernakulam Eagles ( 2013 -- present ) Galatasaray ( 2013 -- present ) Ocean City Nor'easters ( 2008 --
present ) South Georgia United ( 2008 -- present ) References ( edit ) Jump up ^ `` Madejski Stadium information '' . readingfc.co.uk . Retrieved 14 April 2011
. ^ Jump up to : `` The History of Reading Football Club '' . readingfc.co.uk. 2 May 2010 . Archived from the original on 4 February 2010 . Retrieved 29
November 2010 . Jump up ^ Discover gems of our heritage Archived 7 March 2012 at the Wayback Machine. , Reading Chronicle , 10 September 2009 . Jump up ^ `` Elm
Park Reading '' . Old Football Grounds .
</item 1>

<item 2>
List of owners of English football clubs
$260 M Bulkhaul Limited Millwall John Berylson Richard Smith 11 ! $175 M Chestnut Hill Ventures Norwich City ( more information ) Delia Smith and Michael Wynn -
Jones ( 53 % ) Michael Foulger ( 15 % ) 20 ! $30 M Food industry Publishing Poultry Nottingham Forest Evangelos Marinakis 21 ! $650 M Owner of Olympiacos F.C.
Preston North End Trevor Hemmings CVO ( 51.4 % ) 02 ! $720 M Blackpool Tower , horse racing , investment , Northern Trust , Sportech Queens Park Rangers ( more
information ) Tony Fernandes ( 66 % ) Lakshmi Mittal ( 33 % ) 03 ! $345 M $16.4 B Air Asia , Tune Group ArcelorMittal Reading ( more information ) Narin
Niruttinanon ( 50 % ) Sasima Srivikorn ( 25 % ) Sumrith Thanakarnjanasuth ( 25 % ) Sheffield United Abdullah bin Musa'ed ( 50 % ) 03 !
</item 2>

<item 3>
Reading F.C.
CNN world sport . Cable News Network . 31 January 2009 . Retrieved 19 April 2012 . Jump up ^ van Eijden , Han ( 2011 ) . `` Elm Park Reading '' . Old Football
Grounds . Archived from the original on 30 June 2009 . Retrieved 1 June 2011 . Jump up ^ `` Sigurdsson leaving in Club record deal '' . Reading Football Club .
31 August 2010 . Retrieved 6 May 2012 . Jump up ^ `` Fae joins for club record fee '' . 2 August 2007 . Archived from the original on 16 June 2007 . Retrieved 3
August 2007 . Jump up ^ `` Player of the Millennium vote '' . Reading F.C. 5 September 2008 . Archived from the original on 18 September 2009 . Retrieved 18
August 2009 . Jump up ^ `` Russian tycoon Anton Zingarevich completes Reading takeover '' . BBC News . 29 May 2012 .
</item 3>

<item 4>
Reading F.C.
internationals Former players ( edit ) Main article : List of Reading F.C. players Club officials ( edit ) Board of Directors & Senior Club Staff Chief
Executive : Ron Gourlay Commercial Director : Adam Benson Club Secretary : Sue Hewett Financial Controller : Bryan Stabler Directors : Sir John Madejski ( Co
Chairman ) , Sasima Srivikorn ( Co Chairwoman ) , Nigel Howe , Narin Niruttinanon , Sumrith Thanakarnjanasuth , Taweesuk Srisumrid and Theekharoj Piamphongsarn
Management team Director of Football : Brian Tevreden First Team Manager : Jaap Stam Assistant Manager : Andries Ulderink & Said Bakkati First Team Coach :
Michael Gilkes Goalkeeping Coach : Dave Beasant First Team Sports Scientist : Tristan Baker First Team Physio : Jon Urwin Academy Manager : Lee Herron Assistant
Academy Manager : David Dodds Academy Loan Manager : Mikele Leigertwood Kit Manager : Stewart Bannister First Team Head Scout : Steve Shorey Masseur : Dan
Buchanan Managers ( edit ) Main article : List of Reading F.C.
</item 4>

<item 5>
Reading F.C.
. Official website Supporters ' Trust At Reading Reading F.C. on BBC Sport : Club news -- Recent results -- Upcoming fixtures Reading Football Club Current
season Under - 21s & Academy Records & Statistics Honours History History Seasons Thames Valley Royals proposal Grounds Elm Park ( 1896 -- 1998 ) Madejski
Stadium ( 1998 -- present ) People Managers Players with 1 -- 24 appearances 25 -- 99 appearances 100 + appearances Internationals Player of the Season Notable
matches Level 2 play - off finals 1995 2011 2017 Level 3 play - off finals Full Members ' Cup finals 1988 Other matches Portsmouth 7 -- 4 Reading Related
articles Hob Nob Anyone ? Supporters ' Trust At Reading Reading Women Marussia F1 Book : Reading F.C. Category : Reading F.C. Portal : Association football
Commons : Reading F.C. Reading F.C. seasons 1940 -- 41 1941 -- 42 1942 -- 43 1943 -- 44 1944 -- 45 1945 -- 46 1946 -- 47 1947 -- 48 1948 -- 49
</item 5>

<item 6>
Reading F.C.
The following season back in the Championship saw Reading make two high - profile signings in Wayne Bridge and Royston Drenthe in hope of an immediate return to
the Premier League . Reading , however , missed out on the playoffs because of a last minute winner from Brighton & Hove Albion 's Leonardo Ulloa , which meant
they made the playoffs at Reading 's expense . The summer before the 2014 -- 15 season saw further arrivals of Jamie Mackie on loan , Oliver Norwood and the
return of Simon Cox . The club was under a high threat of administration , causing departures of Sean Morrison and Adam le Fondre and a Thai consortium taking
over the club . A good start to Nigel Adkins ' second season in charge was followed by a poor run of results that ended with his sacking after the 6 -- 1 away
defeat to Birmingham City with Steve Clarke taking over the next day in the hope of a promotion push . However , a lack of goals and some poor form in the
league meant the club faced some fears of relegation to League One , but luckily safety was secured with few games to spare .
</item 6>

<item 7>
Reading F.C.
On 24 May 2007 , it was announced that planning permission had been granted to extend the stadium to a capacity of 36,900 . Reading have made plans for a new
training ground at Bearwood Golf Club to replace Hogwood park their current training facility . On 5 July 2016 , at the end of Eamonn Dolan 's funeral , Reading
announced that the North Stand would be renamed the `` Eamonn Dolan Stand '' . Support ( edit ) See also : Supporters ' Trust at Reading Supporters at a Reading
match at Elm Park in 1913 In 2001 , Reading became the first football club to register their fans as an official member of their squad , giving the `` player ''
registered with squad number 13 as ' Reading Fans ' . Rivalries ( edit ) Before going out of business in 1992 , Aldershot were Reading 's biggest rivals . There
was a strong rift between the two sets of fans , with fighting between fans occurring on several occasions . Strong feelings remain between fans of Reading and
fans of Aldershot Town , the refounded club in Aldershot .
</item 7>

<item 8>
Reading F.C.
Reading then finished eighth in the 2006 -- 07 Premier League , their first ever season as a top flight club . Contents ( hide ) 1 History 2 Crest and colours 3
Stadium 4 Support 4.1 Rivalries 5 Sponsorship 5.1 Additional kit sponsors 6 Ownership and finances 7 Players 7.1 First - team squad 7.2 Under - 23 squad 7.3
Under - 18 squad 7.4 Out on loan 8 Records and statistics 8.1 Notable players 8.2 Player of the season 8.3 International players 8.4 Former players 9 Club
officials 10 Managers 11 Women 's team 12 Honours 12.1 Managerial 13 Affiliated clubs 14 References 15 Bibliography 16 External links History ( edit ) Main
article : History of Reading F.C. See also : Thames Valley Royals proposal Reading were formed on 25 December 1871 , following a public meeting at the Bridge
Street Rooms organised by the future club secretary Joseph Edward Sydenham .
</item 8>

<item 9>
Reading F.C.
Retrieved on 17 July 2013 . Jump up ^ HOW SOUTH GEORGIA UNITED BECAME A READING FC AFFILIATE CLUB . South Georgia United . Retrieved on 5 June 2014 .
Bibliography ( edit ) Digby , Bob ( 2001 ) . It 's a World Thing . Oxford , Oxfordshire : Oxford University Press . ISBN 978 - 0 - 19 - 913428 - 1 . Retrieved 2
June 2011 . Yeo , Stephen ( 1976 ) . Religion and Voluntary Organisations in Crisis . Abingdon , Oxfordshire : Taylor & Francis . ISBN 978 - 0 - 85664 - 017 - 9
. Retrieved 1 June 2011 . External links ( edit ) Wikimedia Commons has media related to Reading F.C. . Official website Supporters ' Trust At Reading Reading
F.C.
</item 9>

<item 10>
Reading F.C.
The early matches were played at Reading Recreation Ground , and later the club held fixtures at Reading Cricket Ground , Coley Park and Caversham Cricket
Ground . The switch to professionalism in 1895 resulted in the need for a bigger ground and , to this end , the club moved again , to the purpose - built Elm
Park on 5 September 1896 . In 1913 , Reading had a successful tour of Italy , prompting the leading sports newspaper Corriere della Sera to write `` without
doubt , Reading FC are the finest foreign team seen in Italy '' . The team from the 1926 -- 27 season Reading were elected to the Football League Third Division
South of the Football League in 1920 . Reading 's best performance in the FA Cup came in 1926 -- 27 when they lost to eventual winners Cardiff City at
Wolverhampton in the semi-final , a placement the club would not match again until 2015 , when they lost to holders Arsenal in the semi-final . Reading lost
their place in Division Two in May 1931 , and remained in Third Division South until the outbreak of World War II .
</item 10>

<item 11>
Reading F.C.
Elm Park was Reading 's stadium for 102 years , pictured in 1981 In 1889 , Reading were unable to continue playing at Coley Park as WB Monck ( the local squire
) no longer allowed football due to `` rowdyism ( by ) the rougher elements '' . With club membership exceeding 300 by the time the club went professional in
1895 , Reading required a proper ground . A meeting the following year determined that funding would be difficult . £ 20 was donated by JC Fidler , on the
proviso that `` no liquors were to be sold '' on site . The rest of the cost was financed through donations by wealthy supporters , as well as one large
individual donation . A former gravel pit in West Reading was identified as the site . The first game at Elm Park was held on 5 September 1896 between Reading
and A Roston Bourke 's XI . The visitors were a scratch team from Holloway College . £ 44 was taken on the gate , with an attendance of approximately 2,500 . In
1908 , the club 's annual general meeting proposed moving to a new ground near Reading railway station .
</item 11>

<item 12>
Reading F.C.
This deal continued until the team entered administration in October 2014 . The sponsorship deal ended despite the team surviving and racing in the 2015 Formula
One season . During the 2015 -- 16 season , Waitrose was on the back of the home shirt whilst Euro Cake was on the back of the away shirt , meanwhile Legend
Alliance sponsored the shorts for the season . Waitrose and Euro Cake sponsored the home and away kits respectively again for the 2016 -- 17 season . Cherwell
Software took sponsorship of the back of the home shirt for the 2017 -- 18 season while Euro Cake sponsored the back of the away shirt again for the third
consecutive season . Ownership and finances ( edit ) Reading Football Club ownership structure : 75 % Owned by Renhe Sports Management Ltd , 100 % owned by Xiu
Li Dai and Yongge Dai . 25 % Owned by Narin Niruttinanon Reading F.C.
</item 12>

<item 13>
Reading F.C.
Brentford Bristol City Burton Albion Cardiff City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Millwall Norwich City Nottingham Forest
Preston North End Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Wolverhampton Wanderers Former clubs AFC Bournemouth Blackburn
Rovers Blackpool Brighton & Hove Albion Burnley Charlton Athletic Colchester United Coventry City Crewe Alexandra Crystal Palace Doncaster Rovers Gillingham
Huddersfield Town Leicester City Luton Town Milton Keynes Dons Newcastle United Oldham Athletic Peterborough United Plymouth Argyle Portsmouth Rotherham United
Scunthorpe United Southampton Southend United Stoke City Swansea City Swindon Town Watford West Bromwich Albion West Ham United Wigan Athletic Yeovil Town
Competition Seasons Teams ( winners ) Players ( foreign ) ( International Caps ) Managers ( current ) Stadia Referees Statistics and awards Record EFL Awards
Golden Boot Golden Glove Manager of the Month Player of the Month Hat - tricks Young Player of the Month Finances Club Owners Premier League -- Football League
gulf Sponsors Coca - Cola ( 2004 -- 10 ) Npower ( 2010 -- 13 ) Sky Bet ( 2013 -- 18 ) Associated competitions
</item 13>

<item 14>
Reading F.C.
The last competitive match at Elm Park took place on 3 May 1998 against Norwich City , with Reading losing 1 -- 0 . Reading began the 1998 -- 99 season at the
Madejski Stadium . It was opened on 22 August 1998 when Luton Town were beaten 3 -- 0 . The stadium cost more than £ 50 million to build . For the first time in
its history , Reading Football Club participated in the Premier League in the 2006 -- 07 season . As a result of the sell - out crowds for their first few
fixtures of the season , the club announced their intention , in October 2006 , to make a planning application to extend the ground to between 37,000 and 38,000
seats . The application was made on 24 January 2007 , proposing initially the extension of the East Stand with a further 6,000 seats ( raising capacity to
around 30,000 ) and subsequently extension of the North and South Stands to reach the full proposed capacity .
</item 14>

<item 15>
Reading F.C.
Reading FC - Wikipedia Reading FC Jump to : navigation , search Not to be confused with Reading F.C. Women . Reading Full name Reading Football Club Nickname (
s ) The Royals Founded 1871 ; 147 years ago ( 1871 ) Ground Madejski Stadium Ground Capacity 24,161 Owner Dai Yongge and Dai Xiuli ( majority ) Chairman Sir
John Madejski Manager Jaap Stam League Championship 2016 -- 17 Championship , 3rd Website Club website Home colours Away colours Current season Reading Football
Club ( / ˈrɛdɪŋ / ( listen ) RED - ing ) is a professional association football club based in Reading , Berkshire , England . The team play in the Championship
, the second tier of English football . Reading are nicknamed The Royals , due to Reading 's location in the Royal County of Berkshire , though they were
previously known as The Biscuitmen , due to the town 's association with Huntley and Palmers .
</item 15>

<item 16>
Reading F.C.
25 % Owned by Narin Niruttinanon Reading F.C. Directors : Xiu Li Dai , Yongge Dai , Ronald Gourlay , Narin Niruttinanon , Nigel Howe Players ( edit ) As of 8
January 2018 First - team squad ( edit ) Note : Flags indicate national team as defined under FIFA eligibility rules . Players may hold more than one non-FIFA
nationality . No . Position Player GK Vito Mannone DF Chris Gunter MF Joey van den Berg 5 DF Paul McShane ( captain ) 6 DF Liam Moore 7 MF Roy Beerens 8 MF
George Evans 9 FW Joseph Mendes 10 MF John Swift 11 DF Jordan Obita 12 MF Garath McCleary 14 FW Sone Aluko 15 MF Callum Harriott 16 MF David Edwards 17 FW Modou
Barrow 18 FW Yann Kermorgant 19 MF Leandro Bacuna No .
</item 16>

<item 17>
Reading F.C.
The last ever competitive match played at Elm Park between Reading and Norwich City in May 1998 The year 1998 also saw Reading move into the new 24,200 all -
seater Madejski Stadium , named after Chairman John Madejski . Tommy Burns had taken over from Terry Bullivant but lasted just 18 months before being replaced
by Alan Pardew , who had previously been reserve team manager before being released . The club finished third in 2000 -- 01 qualifying for the play - offs ,
losing 2 -- 3 in the final against Walsall at the Millennium Stadium in Cardiff . Reading returned to Division One for 2002 -- 03 after finishing runners - up
in Division Two . The following season , they finished fourth in Division One and qualified for the play - offs , where they lost in the semi-final to
Wolverhampton Wanderers . Alan Pardew moved to West Ham United the following October and was replaced by Steve Coppell . Reading won the 2005 -- 06 Championship
with a league record 106 points , scoring 99 goals and losing only twice .
</item 17>

<item 18>
Reading F.C.
A board meeting the following year decided that the move would not be possible , as `` there was no chance of a move to the ground near to the GWR railway
stations due to the actions of the Great Western Railway '' . The Madejski Stadium has been Reading 's home ground since 1998 In 1994 , the Taylor Report made
an all - seater stadium compulsory in the top two divisions ( the Premier League and the first division ) . Reading were champions of the second division in
1994 , and were promoted to the first division . Reading became subject to the Taylor requirements , though converting Elm Park to an all - seater stadium would
have been impractical . Instead , a location in Smallmead ( to the south of the town ) was identified as the site for a new stadium . The former council
landfill site was bought for £ 1 , with further conditions that the development of the stadium would include part - funding of the A33 relief road . Expansion
of the club 's home would also allow alternative commercial ventures ( particularly leisure facilities ) and shared use with other teams ( such as rugby union
clubs Richmond and London Irish ) .
</item 18>

<item 19>
Reading F.C.
Established in 1871 , the club is one of the oldest teams in England , but did not join The Football League until 1920 , and had never played in the top tier of
English football league system before the 2006 -- 07 season . The club competed in the 2012 -- 13 Premier League season , having gained promotion at the end of
the 2011 -- 12 season after winning the Championship , but were relegated after just one season back in the top flight . The club played at Elm Park for 102
years between 1896 and 1998 . In 1998 the club moved to the new Madejski Stadium , which is named after the club 's co-chairman Sir John Madejski . The club
holds the record for the number of successive league wins at the start of a season , with a total of 13 wins at the start of the 1985 -- 86 Third Division
campaign and also the record for the number of points gained in the professional league season with 106 points in the 2005 -- 06 Football League Championship
campaign .
</item 19>

<item 20>
Reading F.C.
Reading were promoted to English football 's top division for the first time in their history . The 2006 -- 07 season saw Reading make their first appearance in
the top flight of English football . Reading defied pre-season predictions of relegation to finish the season in eighth place with 55 points . Reading turned
down the chance to play in the UEFA Intertoto Cup . In the run up to their second season in the Premier League , Reading took part in the 2007 Peace Cup in
South Korea . This second season was less successful , however , and Reading were relegated back to the Championship . Reading started the 2008 -- 09 season
with a 15 match unbeaten home run . They finished fourth and qualify for the play - offs , where they lost to Burnley in the semi-final . Manager Steve Coppell
resigned just hours after the game , replaced by Brendan Rodgers . Rodgers left the club by mutual consent on 16 December 2009 and Brian McDermott made
caretaker manager the same day .
</item 20>
=== END ITEM id=652d957af778a547 ===
