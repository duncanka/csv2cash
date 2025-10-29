# pylint: disable=logging-fstring-interpolation, f-string-without-interpolation
import csv
from enum import Enum, auto
import numpy as np
import piecash
from json import load as jsonload
from pathlib import Path
import pandas as pd
from datetime import datetime
from decimal import Decimal
import logging

logger = logging.getLogger(__name__)

class ColumnTypes(Enum):
    DATE = auto()
    DESCRIPTION = auto()
    ORIGINAL_DESCRIPTION = auto()
    AMOUNT = auto()
    TRANSACTION_TYPE = auto()
    CATEGORY = auto()
    ACCOUNT_NAME = auto()
    NOTES = auto()

DEFAULT_COLUMN_NAMES = {
    ColumnTypes.DATE: 'Date',
    ColumnTypes.DESCRIPTION: 'Description',
    ColumnTypes.ORIGINAL_DESCRIPTION: 'Original Description',
    ColumnTypes.AMOUNT: 'Amount',
    ColumnTypes.TRANSACTION_TYPE: 'Transaction Type',
    ColumnTypes.CATEGORY: 'Category',
    ColumnTypes.ACCOUNT_NAME: 'Account Name',
    ColumnTypes.NOTES: 'Notes'
}


def do_csv2cash(path_to_Book, path_to_rawdata, path_to_translationJSON,
                column_names=DEFAULT_COLUMN_NAMES):
    """Performs all CSV -> GNUCash operations"""

    logger.info(f'Function start arguments: {locals()}')

    transactions_compiled = get_compiled_transactions(
        path_to_rawdata, path_to_translationJSON, column_names)
    import2cash(transactions_compiled, path_to_Book)


def do_csv2csv(path_to_csv_export, path_to_rawdata, path_to_translationJSON,
                   column_names=DEFAULT_COLUMN_NAMES):
    """Translates CSV -> GNUCash and writes the result as a multi-split CSV"""

    logger.info(f'Function start arguments: {locals()}')

    transactions_compiled = get_compiled_transactions(
        path_to_rawdata, path_to_translationJSON, column_names)
    write_transactions_to_csv(transactions_compiled, path_to_csv_export)


def get_compiled_transactions(path_to_rawdata,
                              path_to_translationJSON,
                              column_names=DEFAULT_COLUMN_NAMES,
                              returnall=False):
    """Returns DataFrame of compiled transactions"""

    logger.info(f'Function start arguments: {locals()}')

    translation = _get_translation(path_to_translationJSON)
    rawdata = _get_rawdata(path_to_rawdata)
    rawdata_prepped = _prep_and_translate_rawdata(translation, rawdata, column_names)
    transactions_compiled = _compile_transfers(rawdata_prepped, column_names)

    if not returnall:
        return (transactions_compiled)
    else:
        return (transactions_compiled, translation, rawdata, rawdata_prepped)


def get_uncat_transfers(path_to_rawdata, path_to_translationJSON,
                        column_names=DEFAULT_COLUMN_NAMES):
    """Returns DataFrame of uncategorized transfers"""

    logger.info(f'Function start arguments: {locals()}')

    rawdata = _get_rawdata(path_to_rawdata)
    translation = _get_translation(path_to_translationJSON)

    rawdata = _prep_and_translate_rawdata(translation, rawdata, column_names)

    return (rawdata.loc[(rawdata['category_mod'] == 'Uncategorized')])


def write_account_list(path_to_Book, path_to_accountlistfile):
    """ Write list of accounts in book to a text file"""

    logger.info(f'Function start arguments: {locals()}')

    book = piecash.open_book(path_to_Book.as_posix())

    accounts = [account.fullname for account in book.accounts]
    accounts.sort()
    path_to_accountlistfile.write_text('\n'.join(accounts))


##########################################################################
#----GETTING DATA------
##########################################################################


# Open and make translations dictionary
def _get_translation(path_to_translationJSON):
    """Returns dictionary with translations.json data"""

    logger.debug(f'Function start arguments: {locals()}')
    with Path(path_to_translationJSON).open() as translationjson:
        return (jsonload(translationjson))


def _get_rawdata(path_to_rawdata):
    """Returns pandas DF of rawdata csv"""

    logger.debug(f'Function start arguments: {locals()}')
    return (pd.read_csv(path_to_rawdata))


##########################################################################
#----rawdata TRANSLATING & PREP------
##########################################################################
def _prep_and_translate_rawdata(translation, rawdata, column_names):
    """Translates the rawdata using translations JSON dictionary

    Translates the amount, account, and label of the rawdata based on the dictionary provided by the translations JSON file. Also filters out transfers that match an 'IGNORE' translation.
    
    Parameters
    ----------
    translation : dict of dicts
        Holds the tranlastions from rawdata values to GNUCash values. Created using translations JSON file.
    rawdata : DataFrame
        The csv data after going through prep_rawdata().
    
    Returns
    -------
    DataFrame
        csv data with its contents translated and filtered out.
    """

    logger.info(f'Function start')

    amounts_as_credits = []
    amounts_as_abs_vals = []
    accounts_mod = []
    categories_mod = []
    for index, row in rawdata.iterrows():
        logger.debug(f'RAWINDEX={index}, translation started')

        row_amount = row[column_names[ColumnTypes.AMOUNT]]
        account_name = row[column_names[ColumnTypes.ACCOUNT_NAME]]
        category = row[column_names[ColumnTypes.CATEGORY]]
        txn_type = row.get([column_names[ColumnTypes.TRANSACTION_TYPE]], 'credit')


        # To help find duplicates, we need the amount both as an absolute value as a normalized
        # positive/negative credit. If it was originally expressed as a debit, we need to negate it.
        # (txn_type code assumes everything is a credit unless specified otherwise.)
        amt_as_abs_val = abs(row_amount)
        if txn_type == 'debit':
            amt_as_credit = -row_amount
        else:
            amt_as_credit = row_amount

        amounts_as_abs_vals.append(Decimal(str(amt_as_abs_val)))
        amounts_as_credits.append(Decimal(str(amt_as_credit)))

        # Make list of translated Accounts
        uncat_account = translation['Accounts']['Uncategorized']
        accounts_mod.append(translation['Accounts'].get(account_name, uncat_account))

        # Make list of translated Categories
        uncat_category = translation['Categories']['Uncategorized']
        categories_mod.append(translation['Categories'].get(category, uncat_category))

        logger.debug(
            f'RAWINDEX={index}, translated values: amount_as_abs_val={amounts_as_abs_vals[-1]}, amount_as_credit={amounts_as_credits[-1]}, account_mod={accounts_mod[-1]}, category_mod={categories_mod[-1]}'
        )

    rawdata['amount_as_abs_val'] = amounts_as_abs_vals
    rawdata['amount_as_credit'] = amounts_as_credits
    rawdata['account_mod'] = accounts_mod
    rawdata['category_mod'] = categories_mod

    # If something is translated to 'IGNORE', then it will be dropped from rawdata
    rawdata = rawdata[(rawdata['category_mod'] !=
                       'IGNORE')][(rawdata['account_mod'] != 'IGNORE')]

    # Convert Date column to datetime object
    date_col_name = column_names[ColumnTypes.DATE]
    # TODO: Make date format more flexible?
    rawdata[date_col_name] = rawdata[date_col_name].apply(
        lambda x: datetime.strptime(x, '%m/%d/%Y'))

    # See if any duplicates exist. This is to track transfers between equity accounts (ie. internal transactions)
    rawdata['duplicate_abs'] = rawdata.duplicated(subset='amount_as_abs_val', keep=False)

    # Add a checkmark column to the data. If True, then the data has been transferred to the transactions_compiled DataFrame
    rawdata['is_claimed'] = False

    return (rawdata)


##########################################################################
#----------RAW DATA --> gnuCASH COMPATIBLE DATA---------------------------
##########################################################################

def _compile_transfers(rawdata, column_names):
    """Returns DataFrame of processed transaction data"""

    logger.info(f'Function start')

    transactions_compiled = []

    for index, current_transaction in rawdata.iterrows():
        logger.debug(f'RAWINDEX={index}, Compilation process start')
        if rawdata.at[index, 'is_claimed'] == False:
            # Separating the external transactions from internal. Duplicate indicates internal transaction
            internal_trans_tf = _is_internal_transaction(current_transaction,
                                                         rawdata, index)
            if not internal_trans_tf:
                transactions_compiled.append(_make_external_transaction(
                    current_transaction, rawdata, index, column_names))

            # Work on Internal transactions
            elif internal_trans_tf:
                nearest_duplicate = _determine_internal_transactions(
                    current_transaction, rawdata, index, column_names)

                transactions_compiled.append(_make_internal_transaction(
                    current_transaction, nearest_duplicate, rawdata, index, column_names))

    return pd.DataFrame(transactions_compiled)


def _build_full_note(current_transaction, column_names):
    # If there is an original description field, the GNUCash note will be the notes
    # and original description fields concatenated.
    notes = [current_transaction.get(column_names[col_type], None)
             for col_type in [ColumnTypes.NOTES, ColumnTypes.ORIGINAL_DESCRIPTION]]
    return ' '.join(note.replace('\n', ' ') for note in notes
                    if note and not np.isnan(note))

def _make_external_transaction(current_transaction, rawdata, index, column_names):
    """Creates the external transaction data to add to the compiled DataFrame
    
    Parameters
    ----------
    current_transaction : DataFrame
        The row that holds the transaction to be compiled
    rawdata : DataFrame
        The df that holds the initial data collected (rawdata)

    Returns
    -------
    dict
        A dict with the data from current_transaction appended to it
    """

    logger.debug(f'RAWINDEX={index}, External Transaction being generated')

    split1, split2, compiled_transaction = {}, {}, {}

    compiled_transaction['description'] = current_transaction[column_names[ColumnTypes.DESCRIPTION]]
    compiled_transaction['post_date'] = current_transaction[column_names[ColumnTypes.DATE]]
    compiled_transaction['note'] = _build_full_note(current_transaction, column_names)
    split1['account'] = current_transaction['account_mod']
    split1['value'] = current_transaction['amount_as_credit']
    split2['account'] = current_transaction['category_mod']
    split2['value'] = -current_transaction['amount_as_credit']

    compiled_transaction['split1'] = pd.Series(split1)
    compiled_transaction['split2'] = pd.Series(split2)

    rawdata.at[index, 'is_claimed'] = True

    logger.debug(f'RAWINDEX={index}, Transaction generated successfully')
    return compiled_transaction


def _make_internal_transaction(current_transaction, nearest_duplicate, rawdata, index, column_names):
    """Generates and records internal transaction for compiled transactions

    Combines the current_transaction and nearest_duplicate into a single internal transaction statement to be added to a compiled transactions DataFrame
    
    Parameters
    ----------
    current_transaction : DataFrame
        The row from rawdata that holds one transaction statement to be compiled into a single other statement
    nearest_duplicate : DataFrame
        Same as current_transaction, but a different row.
    rawdata : DataFrame
        The df that holds the original data from the rawdata
 
    Returns
    -------
    dict
        A dict with processed data from current_transaction and nearest_duplicate.
    """

    logger.debug(f'RAWINDEX={index}, Internal Transaction being generated')

    split1, split2, compiled_transaction = {}, {}, {}

    # Add transaction information to temporary transaction series
    compiled_transaction['description'] = ' '.join(
        txn[column_names[ColumnTypes.DESCRIPTION]]
        for txn in [current_transaction, nearest_duplicate])
    compiled_transaction['post_date'] = min(*[
        txn[column_names[ColumnTypes.DATE]]
        for txn in [current_transaction, nearest_duplicate]])
    compiled_transaction['note'] = _build_full_note(current_transaction, column_names)

    # Organizes transfer info between split1 and split1
    split1['account'] = current_transaction['account_mod']
    split1['value'] = current_transaction['amount_as_credit']
    split2['account'] = nearest_duplicate['account_mod']
    split2['value'] = nearest_duplicate['amount_as_credit']

    # Add split1 and split2 info to temporary transaction Series
    compiled_transaction['split1'] = pd.Series(split1)
    compiled_transaction['split2'] = pd.Series(split2)

    # Mark the transactions has claimed; prevents duplicate in transaction_compiled
    rawdata.at[index, 'is_claimed'] = True
    rawdata.at[nearest_duplicate['rawdataindex'], 'is_claimed'] = True

    # Change category_mod to Internal transaction. Helps distinguish transactions from one another.
    rawdata.at[index, 'category_mod'] = 'Internal Transaction'
    rawdata.at[nearest_duplicate['rawdataindex'],
               'category_mod'] = 'Internal Transaction'

    logger.debug(f'RAWINDEX={index}, Transaction generated successfully')
    return compiled_transaction


def _determine_internal_transactions(current_transaction, rawdata, index, column_names):
    """Determines the corresponding transaction to current_transaction"""

    logger.debug(f'RAWINDEX={index}, determining corresponding transaction')

    # Find all transactions that have the inverse amount and haven't been transferred
    identical_duplicates = rawdata.loc[
        (rawdata['amount_as_credit'] == -current_transaction['amount_as_credit']) &
        (rawdata['is_claimed'] != True)]

    # Note that this assumes that there won't be an identical inverse transaction on the same day
    date_col_name = column_names[ColumnTypes.DATE]
    nearest_duplicate = min(
        identical_duplicates.iterrows(),
        key=lambda x: abs(x[1][date_col_name] - current_transaction[date_col_name]))

    # Add the index value of the rawdata. This is to mark it in the 'is_claimed' column of rawdata
    rawdataindex = nearest_duplicate[0]
    nearest_duplicate = nearest_duplicate[1]
    nearest_duplicate['rawdataindex'] = rawdataindex
    logger.debug(
        f'RAWINDEX={index}, Duplicate determined to be at RAWINDEX={rawdataindex}.'
    )

    return (nearest_duplicate)


def _is_internal_transaction(current_transaction, rawdata, index):
    """Determines whether the current_transaction is internal"""

    logger.debug(f'RAWINDEX={index}, determining transaction type')

    if not current_transaction['duplicate_abs']:
        logger.debug(
            f'RAWINDEX={index}, Transfer has no duplicate absolute value, therefore external')
        return (False)

    elif current_transaction['duplicate_abs']:
        # Find all transactions that have the inverse amount and haven't been transferred
        identical_duplicates = rawdata.loc[
            (rawdata['amount_as_credit'] == -current_transaction['amount_as_credit']) &
            (rawdata['is_claimed'] != True)]
        if len(identical_duplicates) != 0:
            logger.debug(
                f'RAWINDEX={index}, Transfer has duplicate absolute value and matching transfer, therefore internal'
            )
            return (True)
        else:
            logger.debug(
                f'RAWINDEX={index}, Transfer has duplicate absolute value but no matching transfer, therefore external'
            )
            logger.warning(
                f'RAWINDEX={index}, Transfer has duplicate absolute value but no matching transfer. Previous matches could\'ve been already claimed. Will assume the transaction is external. Be sure to check the transaction to be sure that it is parsed correctly.'
            )
            return (False)


##########################################################################
#-----------PUTTING DATA IN GNUCASH--------------------------------------
##########################################################################
def import2cash(transactions_compiled, path_to_Book):
    """Write compiled transactions to GNUCash Book"""

    logger.info(f'Function start')
    logger.info(f'Length of transactions_compiled: {len(transactions_compiled.index)}')

    book = piecash.open_book(Path(path_to_Book).as_posix(), readonly=False, open_if_lock=True)

    # if the GNUCash Book has one currency, use that currency
    if len(book.commodities) == 1:
        currency = book.commodities[0]
    else:
        raise RuntimeError(
            'GNUCash Book must have 1 commodity. Please make GitHub issue if this is an issue for you.'
        )

    # create "Uncategorized" account if none exists
    try:
        book.accounts(name='Uncategorized')
    except:
        _ = piecash.Account(
            "Uncategorized", "EXPENSE", currency, parent=book.root_account)
        book.save()

    for index, transaction in transactions_compiled.iterrows():
        logger.debug(
            f'COMPILEDINDEX={index}, writing transaction to GNUCashBook')
        _ = piecash.Transaction(
            currency=currency,
            description=transaction['description'],
            post_date=transaction['post_date'].date(),
            splits=[
                piecash.Split(
                    account=book.accounts(
                        name=transaction['split1']['account']),
                    value=transaction['split1']['value']),
                piecash.Split(
                    account=book.accounts(
                        name=transaction['split2']['account']),
                    value=transaction['split2']['value'])
            ])

    book.save()


def write_transactions_to_csv(transactions_compiled, path_to_csv_export):
    field_names = ['Date', 'Description', 'Account', 'Value']
    sorted_txns = transactions_compiled.sort_values(by=['post_date'], inplace=False,
                                                    ascending=False)    
    with Path(path_to_csv_export).open('w') as csv_file:
        csv_writer = csv.DictWriter(csv_file, field_names, lineterminator='\n')
        csv_writer.writeheader()
        for index, transaction in sorted_txns.iterrows():
            logger.debug(
                f'COMPILEDINDEX={index}, writing transaction to CSV')

            txn_date = transaction['post_date'].date()
            description = transaction['description']

            account1 = transaction['split1']['account']
            value1 = transaction['split1']['value']
            row1 = {'Date': txn_date, 'Description': description, 
                    'Account': account1, 'Value': value1}
            csv_writer.writerow(row1)

            account2 = transaction['split2']['account']
            value2 = transaction['split2']['value']
            row2 = {'Account': account2, 'Value': value2}
            csv_writer.writerow(row2)
